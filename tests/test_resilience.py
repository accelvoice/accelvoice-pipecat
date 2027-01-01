"""What the service does when the call does not go smoothly.

A one-sentence demo proves none of this: the socket never drops, nothing is
spoken back, and nobody talks over the bot. These are the cases that only
appear in a real conversation, tested against the service's own state rather
than a live API.
"""

import asyncio
import unittest
import unittest.mock

from accelvoice import APIError

from pipecat_accelvoice.stt import AccelvoiceSTTService, session_config

QUESTIONS = [{"id": "q", "question": "?", "options": [{"id": "yes", "text": "yes"}]}]


def service(**kwargs) -> AccelvoiceSTTService:
    return AccelvoiceSTTService(questions=QUESTIONS, api_key="test-key", **kwargs)


class SessionFieldsTest(unittest.TestCase):
    def test_interruption_onset_is_the_api_s_own_unless_asked_for(self):
        """A field nobody set must not pin a value the server would choose."""
        session = session_config(QUESTIONS, rate=16000, eagerness=None, interval_ms=250)
        self.assertEqual(session["audio"]["input"]["turn_detection"], {"type": "semantic_vad"})

    def test_interruption_onset_is_sent_when_set(self):
        session = session_config(QUESTIONS, rate=16000, eagerness=None, interval_ms=250, interruption_ms=320)
        self.assertEqual(session["audio"]["input"]["turn_detection"]["interruption_duration_ms"], 320)

    def test_readings_are_asked_for_as_often_as_there_are_any(self):
        self.assertEqual(service()._session()["decisions"]["interval_ms"], 250)

    def test_each_turn_s_readings_start_clean_unless_asked_otherwise(self):
        self.assertIs(service()._session()["decisions"]["reset_each_turn"], True)
        kept = service(settings=AccelvoiceSTTService.Settings(reset_each_turn=False))
        self.assertIs(kept._session()["decisions"]["reset_each_turn"], False)

    def test_the_decision_window_is_sent_only_when_set(self):
        self.assertNotIn("window_ms", service()._session()["decisions"])
        set_ = service(settings=AccelvoiceSTTService.Settings(window_ms=10000))
        self.assertEqual(set_._session()["decisions"]["window_ms"], 10000)

    def test_every_setting_has_a_value_at_construction(self):
        """Pipecat validates that no field is left NOT_GIVEN, and warns per turn if one is."""
        settings = service()._settings
        for name in ("questions", "eagerness", "window_ms", "decision_audio", "updates_interval_ms", "reset_each_turn", "interruption_ms"):
            with self.subTest(name):
                self.assertNotIn("NOT_GIVEN", repr(getattr(settings, name)))


class ReconnectTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        """No real backoff: the wait between attempts is not what these assert."""
        patch = unittest.mock.patch("pipecat_accelvoice.stt.exponential_backoff_time", return_value=0)
        patch.start()
        self.addCleanup(patch.stop)

    async def test_a_stream_we_closed_is_not_reconnected(self):
        """Teardown ends the stream too; reconnecting then would reopen a call that is over."""
        stt = service()
        stt._closing = True
        reconnects = []
        stt._request_reconnect = lambda: reconnects.append(1) or asyncio.sleep(0)
        await stt._handle_stream_ended("closed by us")
        self.assertEqual(reconnects, [])

    async def test_a_stream_that_went_away_reconnects(self):
        stt = service()
        stt._connected_at = None
        asked = []
        errors = []

        async def request():
            asked.append(1)

        stt._request_reconnect = request
        stt.push_error = lambda **kw: errors.append(kw) or asyncio.sleep(0)
        await stt._handle_stream_ended("the service closed the session")
        self.assertEqual(len(asked), 1)
        self.assertEqual(errors, [])

    async def test_giving_up_is_permanent_so_a_switcher_can_move_off(self):
        """A session that cannot stay up is not waiting on a longer backoff.

        The tracker allows a few attempts and then stops: the retries before
        the last one are the point of retrying at all, and the attempt that
        gives up must not schedule another.
        """
        stt = service()
        errors, asked = [], []

        async def push_error(**kwargs):
            errors.append(kwargs)

        async def request():
            asked.append(1)

        stt.push_error = push_error
        stt._request_reconnect = request
        attempts = stt._failures.max_consecutive_failures
        for _ in range(attempts):
            stt._connected_at = None  # every attempt died at once
            stt._closing = False
            await stt._handle_stream_ended("refused")
        self.assertEqual(len(asked), attempts - 1, "every attempt but the last should retry")
        self.assertTrue(errors, "giving up must report an error")
        self.assertTrue(errors[-1]["force_treat_as_permanent"])

    async def test_the_receive_handle_is_cleared_before_teardown(self):
        """The handler runs inside the receive task, and a task cannot cancel itself."""
        stt = service()
        stt._receive_task = object()
        stt._connected_at = None
        stt._request_reconnect = lambda: asyncio.sleep(0)
        await stt._handle_stream_ended("gone")
        self.assertIsNone(stt._receive_task)


class SessionEndedTest(unittest.IsolatedAsyncioTestCase):
    """The API ended the session and said why: the reason decides what follows.

    A session that ran its course is replaced quietly, one that hit a passing
    fault is retried after a backoff, and one the API will refuse again is
    reported as permanent at once.
    """

    def setUp(self):
        patch = unittest.mock.patch("pipecat_accelvoice.stt.exponential_backoff_time", return_value=0)
        patch.start()
        self.addCleanup(patch.stop)
        self.stt = service()
        self.stt._connected_at = None
        self.errors, self.asked = [], []

        async def push_error(**kwargs):
            self.errors.append(kwargs)

        async def request():
            self.asked.append(1)

        self.stt.push_error = push_error
        self.stt._request_reconnect = request

    def ended(self, code: str, close_code: int, **said) -> APIError:
        return APIError({"code": code, "message": "ended", **said}, close_code=close_code)

    async def test_a_session_that_ran_its_course_is_replaced_without_an_error(self):
        for code in ("input_idle_timeout", "session_duration_exceeded"):
            await self.stt._handle_session_ended(self.ended(code, 4408))
        self.assertEqual(len(self.asked), 2)
        self.assertEqual(self.errors, [])
        self.assertEqual(self.stt._failures.count, 0, "a natural end is not a failure")

    async def test_its_error_event_is_not_reported_either(self):
        await self.stt._on_event({"type": "error", "error": {"code": "input_idle_timeout", "message": "idle"}})
        self.assertEqual(self.errors, [])

    async def test_a_fault_the_api_marks_retryable_is_retried(self):
        await self.stt._handle_session_ended(self.ended("lease_expired", 4403, retryable=True))
        self.assertEqual(len(self.asked), 1)
        self.assertEqual(self.errors, [])

    async def test_the_retry_waits_at_least_as_long_as_the_api_asks(self):
        slept = []

        async def sleep(seconds):
            slept.append(seconds)

        with unittest.mock.patch("pipecat_accelvoice.stt.asyncio.sleep", sleep):
            ended = APIError({"code": "lease_expired", "message": "ended", "retryable": True},
                             close_code=4403, retry_after=5.0)
            await self.stt._handle_session_ended(ended)
        self.assertEqual(slept, [5.0])
        self.assertEqual(len(self.asked), 1)

    async def test_a_fault_the_api_marks_not_retryable_is_permanent_at_once(self):
        """The server's flag decides, whatever the code's name suggests."""
        await self.stt._handle_session_ended(self.ended("concurrency_limit", 4429, retryable=False))
        self.assertEqual(self.asked, [])
        self.assertTrue(self.errors[-1]["force_treat_as_permanent"])

    async def test_a_refusal_that_will_repeat_is_permanent_at_once(self):
        """4403 also closes a lapsed lease; the code, not the close code, says which."""
        await self.stt._handle_session_ended(self.ended("account_suspended", 4403))
        self.assertEqual(self.asked, [])
        self.assertTrue(self.errors[-1]["force_treat_as_permanent"])
        self.assertIn("account_suspended", self.errors[-1]["error_msg"])

    async def test_a_spent_quota_is_permanent_at_once(self):
        await self.stt._handle_session_ended(self.ended("quota_exceeded", 4429))
        self.assertEqual(self.asked, [])
        self.assertTrue(self.errors[-1]["force_treat_as_permanent"])


class FailedFeatureTest(unittest.IsolatedAsyncioTestCase):
    """A feature that is not working must not look like a quiet caller.

    The service says so explicitly, with a failed transcription or a session
    that finished failed, and swallowing that makes a dead feature read
    afterwards as a caller who said nothing. A decision the model could not
    compute is not among them: the API skips it and the next reading comes
    as usual, and the session's receipt says whether any were lost.
    """

    def setUp(self):
        self.stt = service()
        self.errors = []

        async def push_error(error_msg=None, **kwargs):
            self.errors.append(error_msg)

        self.stt.push_error = push_error

    async def test_a_failed_transcription_is_reported_once_until_the_next_turn(self):
        failed = {"type": "conversation.item.input_audio_transcription.failed", "error": {}}
        await self.stt._on_event(failed)
        await self.stt._on_event(failed)
        self.assertEqual(len(self.errors), 1)
        await self.stt._on_event({"type": "input_audio_buffer.speech_started"})
        await self.stt._on_event(failed)
        self.assertEqual(len(self.errors), 2)

    async def test_a_failed_transcription_is_reported(self):
        await self.stt._on_event({
            "type": "conversation.item.input_audio_transcription.failed",
            "error": {"code": "transcription_failed", "message": "Transcription unavailable"},
        })
        self.assertIn("transcription", self.errors[0])

    async def test_a_session_that_finished_failed_names_the_features(self):
        await self.stt._on_event({
            "type": "accelvoice.session.finished",
            "status": "failed",
            "features": {"transcription": "failed", "decisions": "failed", "end_of_turn": "ok"},
        })
        self.assertEqual(len(self.errors), 1)
        self.assertIn("transcription", self.errors[0])
        self.assertIn("decisions", self.errors[0])
        self.assertNotIn("end_of_turn", self.errors[0])

    async def test_a_completed_session_that_lost_decisions_says_so(self):
        await self.stt._on_event({
            "type": "accelvoice.session.finished",
            "status": "completed",
            "features": {"transcription": "ok", "decisions": "failed", "end_of_turn": "ok"},
        })
        self.assertEqual(len(self.errors), 1)
        self.assertIn("decision", self.errors[0])

    async def test_a_pipeline_that_ends_asks_for_the_receipt_and_waits_for_it(self):
        asked = []

        class Connection:
            closed = False

            async def finish_session(self):
                asked.append(1)

        async def receive():
            await asyncio.sleep(0)
            await self.stt._on_event({
                "type": "accelvoice.session.finished", "status": "completed", "features": {"decisions": "failed"},
            })

        self.stt._connection = Connection()
        self.stt._receive_task = asyncio.ensure_future(receive())
        await self.stt._finish_session()
        self.assertEqual(asked, [1])
        self.assertEqual(len(self.errors), 1)

    async def test_no_session_means_no_receipt_to_ask_for(self):
        await self.stt._finish_session()
        self.assertEqual(self.errors, [])

    async def test_a_session_that_finished_cleanly_says_nothing(self):
        await self.stt._on_event({"type": "accelvoice.session.finished", "status": "completed"})
        self.assertEqual(self.errors, [])

    async def test_a_ready_reading_is_still_a_reading(self):
        """The failure path must not swallow the ordinary one."""
        pushed = []
        self.stt.push_frame = lambda frame, *a, **k: pushed.append(frame) or asyncio.sleep(0)
        await self.stt._on_event({
            "type": "accelvoice.decision.updated",
            "status": "ready",
            "results": [{"id": "q", "options": [{"id": "yes", "probability": 0.9}]}],
        })
        self.assertEqual(len(pushed), 1)
        self.assertEqual(self.errors, [])


class SessionSurfaceTest(unittest.IsolatedAsyncioTestCase):
    """What a developer can and cannot reach of the session.

    The session is composed from the named settings alone: transcription,
    decisions and semantic turn detection, and nothing else asked for. A key put
    anywhere else changes nothing about the session that runs, so the way to
    be wrong here is to accept one and ignore it.
    """

    def test_the_session_asks_for_transcription_decisions_and_semantic_turns(self):
        session = session_config(QUESTIONS, rate=16000, eagerness=None, interval_ms=250)
        self.assertEqual(session["audio"]["input"]["transcription"], {"interim_results": True})
        self.assertEqual(session["decisions"]["questions"], QUESTIONS)
        self.assertEqual(session["audio"]["input"]["turn_detection"]["type"], "semantic_vad")

    def test_the_session_asks_for_nothing_beyond_what_it_composes(self):
        """Every key is one of the named settings; nothing is carried in by accident."""
        session = session_config(QUESTIONS, rate=16000, eagerness=None, interval_ms=250)
        self.assertEqual({"audio", "decisions"}, set(session))
        self.assertEqual({"input"}, set(session["audio"]))
        self.assertEqual({"format", "transcription", "turn_detection"}, set(session["audio"]["input"]))
        self.assertEqual({"questions", "interval_ms", "reset_each_turn"}, set(session["decisions"]))

    def test_passthrough_is_refused_rather_than_dropped(self):
        with self.assertRaises(ValueError) as refused:
            service(settings=AccelvoiceSTTService.Settings(extra={"something": True}))
        self.assertIn("something", str(refused.exception))

    def test_no_passthrough_constructs_normally(self):
        self.assertIsNotNone(service())
        self.assertIsNotNone(service(settings=AccelvoiceSTTService.Settings(eagerness="low")))

    async def test_passthrough_at_runtime_is_reported_not_swallowed(self):
        stt = service()
        errors = []

        async def push_error(error_msg=None, **kwargs):
            errors.append(error_msg)

        stt.push_error = push_error
        await stt._update_settings(AccelvoiceSTTService.Settings(extra={"something": True}))
        self.assertTrue(errors)
        self.assertIn("something", errors[0])


class CommitRaceTest(unittest.IsolatedAsyncioTestCase):
    """Closing an item the service has already closed is agreement, not failure.

    Under semantic VAD the session closes items on its own schedule, and
    `_committed` only turns over when the acknowledgment arrives a round trip
    later. A turn ended by hand inside that window asks for a state already
    reached, and the refusal that comes back was being pushed as an error on
    a turn that measured perfectly well.
    """

    def setUp(self):
        self.stt = service()
        self.errors = []

        async def push_error(error_msg=None, **kwargs):
            self.errors.append(error_msg)

        self.stt.push_error = push_error

    async def test_a_refused_commit_we_sent_is_not_an_error(self):
        self.stt._commit_sent = True
        await self.stt._on_event({"type": "error", "error": {"code": "input_audio_buffer_commit_empty", "message": "No active audio to commit"}})
        self.assertEqual(self.errors, [])
        self.assertTrue(self.stt._committed, "the item is closed, which is what we were asking for")

    async def test_the_same_refusal_unprompted_is_an_error(self):
        """Nothing was sent, so the service is reporting a state we did not ask for."""
        self.stt._commit_sent = False
        await self.stt._on_event({"type": "error", "error": {"code": "input_audio_buffer_commit_empty", "message": "No active audio to commit"}})
        self.assertEqual(self.errors, ["No active audio to commit"])

    async def test_any_other_refusal_of_our_commit_is_still_an_error(self):
        self.stt._commit_sent = True
        await self.stt._on_event({"type": "error", "error": {"message": "session expired"}})
        self.assertEqual(self.errors, ["session expired"])

    async def test_the_acknowledgment_clears_the_wait(self):
        self.stt._commit_sent = True
        await self.stt._on_event({"type": "input_audio_buffer.committed"})
        self.assertFalse(self.stt._commit_sent)
        self.assertTrue(self.stt._committed)

    async def test_a_new_turn_forgets_an_unanswered_commit(self):
        """Otherwise one turn's race would excuse the next turn's real error."""
        self.stt._commit_sent = True
        await self.stt._on_event({"type": "input_audio_buffer.speech_started"})
        self.assertFalse(self.stt._commit_sent)
        await self.stt._on_event({"type": "error", "error": {"code": "input_audio_buffer_commit_empty", "message": "No active audio to commit"}})
        self.assertEqual(self.errors, ["No active audio to commit"])


class PlaybackTest(unittest.IsolatedAsyncioTestCase):
    async def test_playback_is_reported_once_per_change(self):
        """The API reads playback while deciding an interruption; repeats tell it nothing."""
        stt = service()
        sent = []

        class Connection:
            async def set_playback(self, active):
                sent.append(active)

        stt._connection = Connection()
        await stt._set_playback(True)
        await stt._set_playback(True)
        await stt._set_playback(False)
        self.assertEqual(sent, [True, False])

    async def test_playback_without_a_session_is_not_an_error(self):
        """A bot can start speaking before the socket is open; that is not a failure."""
        stt = service()
        stt._connection = None
        await stt._set_playback(True)


if __name__ == "__main__":
    unittest.main()
