"""What the service makes of the events the socket actually carries.

The events here are the shapes the v1 server emits, not shapes invented for
the test: `accelvoice.decision.updated` reports its reading at the top level
and echoes the model's own payload under `data`. The echo is uncontracted —
the server forwards it as an object with results, as a bare list, or not at
all — so a service that reads the reading out of `data` is reading a shape
promised to nobody, and on a release where the echo is a bare list it sees no
decisions whatever. The top-level `status` and `results` are the contract,
and the whole point of the integration is the decisions.
"""

import asyncio
import unittest

from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from pipecat.transcriptions.language import Language
from pipecat_accelvoice import AccelvoiceSTTService, DecisionReadingFrame

QUESTIONS = [{"id": "reason", "question": "What is the caller calling about?",
              "options": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}]}]

RESULTS = [{"id": "reason", "options": [{"id": "a", "text": "A", "probability": 0.92},
                                        {"id": "b", "text": "B", "probability": 0.08}]}]


def decision_event(results, *, status, data):
    """An `accelvoice.decision.updated` as `_format_decision_event` writes it."""
    return {"type": "accelvoice.decision.updated", "item_id": "item_1",
            "window": {"start_ms": 0, "end_ms": 400}, "status": status,
            "results": results, "data": data}


class EventTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.service = AccelvoiceSTTService(questions=QUESTIONS, api_key="av_test")
        self.pushed = []

        async def capture(frame, direction=None):
            self.pushed.append(frame)

        self.service.push_frame = capture
        self.service.broadcast_frame = lambda *args, **kwargs: asyncio.sleep(0)

    def readings(self):
        return [frame for frame in self.pushed if isinstance(frame, DecisionReadingFrame)]

    async def test_a_reading_becomes_a_frame_when_the_echo_is_a_bare_list(self):
        """The model's own payload is the results, with no status beside them."""
        self.service._audio_ms = 400.0
        await self.service._on_event(decision_event(RESULTS, status="ready", data=RESULTS))
        self.assertEqual(len(self.readings()), 1)
        self.assertEqual(self.readings()[0].results, RESULTS)
        self.assertEqual(self.readings()[0].audio_ms, 400)

    async def test_a_reading_becomes_a_frame_when_the_head_sends_a_dict(self):
        self.service._audio_ms = 80.0
        await self.service._on_event(
            decision_event(RESULTS, status="ready", data={"results": RESULTS, "elapsed_ms": 12.5})
        )
        self.assertEqual(len(self.readings()), 1)
        self.assertEqual(self.readings()[0].audio_ms, 80)

    async def test_a_reading_that_is_not_ready_is_not_a_frame(self):
        await self.service._on_event(decision_event([], status="no_input", data={"results": []}))
        await self.service._on_event(decision_event([], status="pending", data={"results": []}))
        self.assertEqual(self.readings(), [])

    async def test_end_of_turn_is_reported_with_the_audio_position(self):
        seen = []

        @self.service.event_handler("on_end_of_turn")
        async def on_end_of_turn(_service, *args):
            seen.append(args)

        self.service._audio_ms = 1280.0
        await self.service._on_event(
            {"type": "accelvoice.end_of_turn.updated", "status": "hold", "probability": 0.2, "threshold": 0.6}
        )
        # Pipecat runs an async event handler as its own task.
        await asyncio.sleep(0)
        self.assertEqual(seen, [("hold", 0.2, 0.6, 1280)])

    async def test_the_transcript_is_interim_until_it_is_completed(self):
        await self.service._on_event({"type": "input_audio_buffer.speech_started"})
        for text, language in (("my inter-", "en"), ("my internet keeps", "fr")):
            await self.service._on_event(
                {"type": "accelvoice.transcript.updated", "status": "provisional", "final": False, "text": text,
                 "language": language, "language_confidence": 0.7}
            )
        # The deltas arrive together as the turn closes; they are not interim.
        await self.service._on_event(
            {"type": "conversation.item.input_audio_transcription.delta", "delta": "my internet keeps dropping"}
        )
        interim = [f for f in self.pushed if isinstance(f, InterimTranscriptionFrame)]
        self.assertEqual([f.text for f in interim], ["my inter-", "my internet keeps"])
        # Each transcript is in the language the API says it transcribed in,
        # which in auto mode can change as the caller goes on.
        self.assertEqual([f.language for f in interim], [Language.EN, Language.FR])
        await self.service._on_event(
            {"type": "conversation.item.input_audio_transcription.completed",
             "transcript": "my internet keeps dropping", "language": "fr", "language_confidence": 0.9}
        )
        finals = [f for f in self.pushed if type(f) is TranscriptionFrame]
        self.assertEqual([f.text for f in finals], ["my internet keeps dropping"])
        self.assertEqual([f.language for f in finals], [Language.FR])


if __name__ == "__main__":
    unittest.main()
