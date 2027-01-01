"""What changes on an open session, the rate audio goes at, and the eager end of turn.

Questions and messages change on the session that is open, so a call keeps
its turn and its audio; anything else needs a new session. The conversation
is the application's to send, whole each time, six turns at most.
"""

import asyncio
import unittest
import unittest.mock

from pipecat.frames.frames import EagerTranscriptionFrame, UserTurnResponseCancelFrame
from pipecat.turns.user_turn_strategies import EagerUserTurnStrategies, ExternalUserTurnStrategies

from pipecat_accelvoice.stt import AccelvoiceSTTService, session_config

QUESTIONS = [{"id": "q", "question": "?", "options": [{"id": "yes", "text": "yes"}, {"id": "no", "text": "no"}]}]
MOVED = [dict(QUESTIONS[0], id="moved")]
TURNS = [{"role": "user" if n % 2 else "assistant", "content": f"turn {n}"} for n in range(8)]


def service(**kwargs) -> AccelvoiceSTTService:
    return AccelvoiceSTTService(questions=QUESTIONS, api_key="test-key", **kwargs)


class RateTest(unittest.TestCase):
    def test_a_rate_the_api_takes_is_sent_as_it_is(self):
        stt = service()
        for rate in (8000, 16000, 24000):
            with self.subTest(rate):
                stt._sample_rate = rate
                self.assertEqual(stt.send_sample_rate, rate)
                self.assertEqual(stt._session()["audio"]["input"]["format"], {"type": "audio/pcm", "rate": rate})

    def test_any_other_rate_goes_at_the_model_s_own(self):
        stt = service()
        for rate in (44100, 48000, 11025):
            with self.subTest(rate):
                stt._sample_rate = rate
                self.assertEqual(stt.send_sample_rate, 16000)


class SessionTest(unittest.TestCase):
    def test_messages_go_with_the_questions_when_there_are_any(self):
        session = session_config(QUESTIONS, rate=16000, eagerness=None, interval_ms=250, messages=TURNS[:2])
        self.assertEqual(session["decisions"]["messages"], TURNS[:2])
        self.assertNotIn("messages", session_config(QUESTIONS, rate=16000, eagerness=None, interval_ms=250)["decisions"])

    def test_no_questions_means_no_decisions(self):
        self.assertNotIn("decisions", session_config([], rate=16000, eagerness=None, interval_ms=250))

    def test_nothing_of_the_conversation_is_sent_unless_given(self):
        self.assertNotIn("messages", service()._session()["decisions"])

    def test_the_api_not_the_plugin_limits_the_messages(self):
        """The API refuses more than it reads, with its own error; a second copy of the limit here would drift."""
        stt = service(settings=AccelvoiceSTTService.Settings(messages=TURNS))
        self.assertEqual(stt._session()["decisions"]["messages"], TURNS)


class InPlaceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stt = service()
        self.reconnects, self.errors, self.sent = [], [], []
        self.stt._request_reconnect = lambda: self.reconnects.append(1) or asyncio.sleep(0)
        self.stt.push_error = lambda msg=None, **kw: self.errors.append(msg) or asyncio.sleep(0)

        sent = self.sent

        self.failing = False
        test = self

        class Connection:
            closed = False

            async def update_session(self, session):
                if test.failing:
                    raise RuntimeError("refused")
                sent.append(session)
                await asyncio.sleep(0.05)  # the SDK's pacing, shortened

        self.stt._connection = Connection()
        # The open session was opened with the service's questions.
        self.stt._open_has_decisions = True
        self.task = asyncio.ensure_future(self.stt._update_decisions(self.stt._connection))
        self.addAsyncCleanup(self.stop)

    async def stop(self):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def update(self, **fields):
        await self.stt._update_settings(AccelvoiceSTTService.Settings(**fields))

    async def test_questions_and_messages_change_on_the_open_session(self):
        await self.update(questions=MOVED)
        await asyncio.sleep(0.01)
        # Sent while the first is still being paced: they go together, as they stand last.
        await self.update(messages=TURNS[:2])
        await self.update(messages=TURNS[:3])
        await asyncio.sleep(0.15)
        self.assertEqual(self.reconnects, [])
        self.assertEqual(self.sent, [
            {"decisions": {"questions": MOVED}},
            {"decisions": {"messages": TURNS[:3]}},
        ])

    async def test_anything_else_opens_a_new_session(self):
        await self.update(eagerness="high")
        await asyncio.sleep(0.01)
        self.assertEqual(self.reconnects, [1])
        self.assertEqual(self.sent, [])

    async def test_a_new_decision_window_opens_a_new_session_with_it(self):
        await self.update(window_ms=10000)
        await asyncio.sleep(0.01)
        self.assertEqual(self.reconnects, [1])
        self.assertEqual(self.sent, [])
        self.assertEqual(self.stt._session()["decisions"]["window_ms"], 10000)

    async def test_choosing_which_audio_decisions_read_opens_a_new_session(self):
        await self.update(decision_audio="all")
        await asyncio.sleep(0.01)
        self.assertEqual(self.reconnects, [1])
        self.assertEqual(self.stt._session()["decisions"]["audio"], "all")

    async def test_removing_every_question_opens_a_session_without_decisions(self):
        await self.update(questions=[])
        await asyncio.sleep(0.01)
        self.assertEqual(self.reconnects, [1])
        self.assertNotIn("decisions", self.stt._session())

    async def test_questions_for_a_session_opened_without_any_open_a_new_session(self):
        """In place, the API would take its own defaults for every other decision setting."""
        self.stt._open_has_decisions = False
        await self.update(questions=MOVED, window_ms=10000)
        await asyncio.sleep(0.01)
        self.assertEqual(self.reconnects, [1])
        self.assertEqual(self.sent, [])
        self.assertEqual(self.stt._session()["decisions"]["window_ms"], 10000)
        self.stt._open_has_decisions = False
        self.reconnects.clear()
        await self.update(questions=QUESTIONS)
        await asyncio.sleep(0.01)
        self.assertEqual(self.reconnects, [1])
        self.assertEqual(self.sent, [])

    async def test_an_update_the_open_session_refuses_is_reported(self):
        self.failing = True
        await self.update(questions=MOVED)
        await asyncio.sleep(0.01)
        self.assertEqual(self.errors, ["could not update the decisions: refused"])

    async def test_an_update_lost_with_the_session_is_carried_to_the_next(self):
        self.failing = True
        self.stt._connection.closed = True
        await self.update(questions=MOVED)
        await asyncio.sleep(0.01)
        self.assertEqual(self.errors, [])
        self.assertEqual(self.stt._changed, {"questions"})


class EagerEndOfTurnTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stt = service(enable_eager_end_of_turn=True)
        self.pushed = []
        self.stt.push_frame = lambda frame, *a, **k: self.pushed.append(frame) or asyncio.sleep(0)
        self.stt.broadcast_frame = lambda *a, **k: asyncio.sleep(0)

    async def say(self, interim: str, *statuses: str):
        await self.stt._on_event({"type": "accelvoice.transcript.updated", "text": interim, "final": False})
        for status in statuses:
            await self.stt._on_event({"type": "accelvoice.end_of_turn.updated", "status": status,
                                      "probability": 0.9, "threshold": 0.6})

    def kinds(self):
        return [type(f) for f in self.pushed if isinstance(f, (EagerTranscriptionFrame, UserTurnResponseCancelFrame))]

    async def test_the_reply_starts_when_the_caller_sounds_finished(self):
        await self.stt._on_event({"type": "input_audio_buffer.speech_started"})
        await self.say("I want my money back", "speaking", "eot", "eot")
        eager = [f for f in self.pushed if isinstance(f, EagerTranscriptionFrame)]
        self.assertEqual([f.text for f in eager], ["I want my money back"])
        await self.stt._on_event({"type": "conversation.item.input_audio_transcription.completed",
                                  "transcript": "I want my money back."})
        self.assertFalse(self.stt.eager_end_of_turn_pending)
        self.assertEqual(self.kinds(), [EagerTranscriptionFrame])

    async def test_speech_that_goes_on_withdraws_it(self):
        await self.stt._on_event({"type": "input_audio_buffer.speech_started"})
        await self.say("I want my money", "eot")
        await self.say("I want my money back for", "speaking")
        self.assertEqual(self.kinds(), [EagerTranscriptionFrame, UserTurnResponseCancelFrame])

    async def test_no_reply_starts_on_half_a_word(self):
        await self.stt._on_event({"type": "input_audio_buffer.speech_started"})
        await self.say("I want my mon-", "eot")
        self.assertEqual(self.kinds(), [])

    async def test_off_by_default_and_the_turns_stay_external(self):
        plain = service()
        plain.push_frame = lambda frame, *a, **k: self.pushed.append(frame) or asyncio.sleep(0)
        plain.broadcast_frame = lambda *a, **k: asyncio.sleep(0)
        await plain._on_event({"type": "input_audio_buffer.speech_started"})
        await plain._on_event({"type": "accelvoice.transcript.updated", "text": "Yes", "final": False})
        await plain._on_event({"type": "accelvoice.end_of_turn.updated", "status": "eot"})
        self.assertEqual(self.kinds(), [])
        self.assertIs(type(plain.service_metadata_frame().user_turn_strategies), ExternalUserTurnStrategies)
        self.assertIsInstance(self.stt.service_metadata_frame().user_turn_strategies, EagerUserTurnStrategies)


if __name__ == "__main__":
    unittest.main()


class QuietCallTest(unittest.IsolatedAsyncioTestCase):
    async def test_minutes_of_silence_are_not_a_dropped_stream(self):
        """The SDK's own wait is two minutes; a call can be quiet for longer."""
        stt = service()
        asked = {}

        class Connection:
            def events(self, *, timeout_s=120.0):
                asked["timeout_s"] = timeout_s
                return self

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        stt._connection = Connection()
        stt._closing = True  # the stream closing is ours, so nothing reconnects
        await stt._receive()
        self.assertGreaterEqual(asked["timeout_s"], 3600)
