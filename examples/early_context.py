"""The foundational example: a recording in, a decision acted on before the turn ends.

One authored question, one read-only lookup it can start, and a text model
that is handed the result in its instruction when the caller stops. The
recording is paced in real time, as a microphone would deliver it; nothing
is spoken back.

    export ACCELVOICE_API_KEY=... GEMINI_API_KEY=...
    uv pip install pipecat-accelvoice "pipecat-ai[google]"
    python early_context.py caller.wav     # 16 kHz mono PCM16
"""

import asyncio
import os
import sys
import time
import wave

from loguru import logger
from pipecat.frames.frames import EndFrame, InputAudioRawFrame, LLMFullResponseEndFrame, LLMTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.google.llm import GoogleLLMService
from pipecat.workers.runner import WorkerRunner

from pipecat_accelvoice import AccelvoiceSTTService, DecisionGate, EarlyContext, Question

RATE = 16_000
CALLER = {"account_id": "AC-40193"}

# One question, scored several times a second. Its wording is the whole
# specification of when the lookup is worth starting.
QUESTIONS = [
    Question(
        id="account",
        question="Is the caller asking about something on their own account?",
        options=[{"id": "yes", "text": "yes"}, {"id": "no", "text": "no"}],
        call=lambda option: ("account_record", CALLER) if option == "yes" else None,
    ),
]


async def account_record(args: dict) -> dict:
    """A stand-in for the CRM: one round trip, then the record."""
    await asyncio.sleep(0.7)
    return {"account_id": args["account_id"], "name": "Dana Kessler", "plan": "Fibre 500", "contract_ends": "2027-03-01"}


def instruction(fetched: dict) -> str:
    """The model's instruction, with whatever has been fetched written in as facts."""
    lines = ["You answer the support line of a broadband provider, in one or two spoken sentences."]
    if "account_record" in fetched:
        lines.append(f"The caller's account: {fetched['account_record']}")
    else:
        lines.append("If a fact you need is missing, say what you will do to get it.")
    return "\n".join(lines)


class PrintAnswer(FrameProcessor):
    """Collects the model's text and prints it when the answer is complete."""

    def __init__(self, done: asyncio.Event, **kwargs):
        super().__init__(**kwargs)
        self._done = done
        self._text = ""

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            self._text += frame.text
        elif isinstance(frame, LLMFullResponseEndFrame):
            print(f"\nanswer: {self._text.strip()}")
            self._done.set()
        await self.push_frame(frame, direction)


async def main(path: str):
    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    with wave.open(path) as handle:
        assert (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) == (RATE, 1, 2), "16 kHz mono PCM16"
        pcm = handle.readframes(handle.getnframes())

    stt = AccelvoiceSTTService(questions=[q.authored() for q in QUESTIONS])
    gate = DecisionGate(QUESTIONS, bar=0.6, dwell_ms=250)
    early = EarlyContext(tools={"account_record": account_record}, instruction=instruction)
    llm = GoogleLLMService(
        api_key=os.environ["GEMINI_API_KEY"],
        settings=GoogleLLMService.Settings(model="gemini-3.8-flash", system_instruction=instruction({})),
    )
    aggregators = LLMContextAggregatorPair(LLMContext())
    done = asyncio.Event()

    started = time.monotonic()

    @early.event_handler("on_tool_started")
    async def on_tool_started(_, call):
        print(f"{time.monotonic() - started:5.1f}s  {call.name} started, {call.started_audio_ms} ms into the audio")

    @early.event_handler("on_context_updated")
    async def on_context_updated(_, because, text):
        print(f"{time.monotonic() - started:5.1f}s  instruction rewritten: {because}")

    # Before the assistant aggregator: it keeps the model's text frames for the
    # context and does not pass them on.
    pipeline = Pipeline([stt, gate, early, aggregators.user(), llm, PrintAnswer(done), aggregators.assistant()])
    worker = PipelineWorker(pipeline, params=PipelineParams(audio_in_sample_rate=RATE))

    async def feed():
        # 20 ms frames, paced; then silence until the model has answered, since
        # the end of the turn is decided on audio after the last word.
        frame_bytes = RATE * 2 * 20 // 1000
        offset, deadline = 0, asyncio.get_running_loop().time()
        while not done.is_set():
            chunk = pcm[offset : offset + frame_bytes] or bytes(frame_bytes)
            offset += frame_bytes
            await worker.queue_frame(InputAudioRawFrame(audio=chunk, sample_rate=RATE, num_channels=1))
            deadline += 0.02
            await asyncio.sleep(max(0.0, deadline - asyncio.get_running_loop().time()))
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    feeder = asyncio.create_task(feed())
    await runner.run()
    await feeder


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
