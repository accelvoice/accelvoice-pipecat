"""The decision gate: confident enough, for long enough.

Readings arrive on every frame of audio and most of them are not yet worth
acting on. The gate turns them into commitments — one per question, replaced
when the stream changes its mind — and nothing else in the pipeline reads a
raw probability.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from accelvoice.events import DecisionResult
from pipecat.frames.frames import Frame, ProposedUserStartedSpeakingFrame, UserStartedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .frames import DecisionCommitFrame, DecisionReadingFrame


@dataclass(frozen=True)
class Question:
    """One authored question, and what each of its answers calls.

    Parameters:
        id: The question's id, as the API reports it.
        question: The question, as the model is asked it. This is the
            whole specification — no tool name, no schema — so its wording is
            the lever that moves results.
        options: ``{"id", "text"}`` each.
        call: Maps a winning option to ``(tool name, arguments)``, or None
            when that answer calls nothing.
    """

    id: str
    question: str
    options: list[dict[str, str]]
    call: Callable[[str], tuple[str, dict[str, Any]] | None]

    def authored(self) -> dict[str, Any]:
        """The question as the API takes it: without ``call``, which is ours."""
        return {"id": self.id, "question": self.question, "options": self.options}


class Gates:
    """Bar plus dwell, over every authored question, with nothing around it.

    Two numbers rather than one, because they are not worth the same: a
    higher bar makes a commitment a little more often right and a good deal
    rarer. Requiring the leader to hold for a few hundred milliseconds buys
    more than raising the bar does.
    """

    def __init__(self, questions: list[Question], *, bar: float, dwell_ms: int):
        self._questions = {question.id: question for question in questions}
        self._bar = bar
        self._dwell_ms = dwell_ms
        self._state: dict[str, dict[str, Any]] = {}
        self.flips = 0

    def reset(self):
        self._state = {}

    def read(self, results: list[DecisionResult], audio_ms: int) -> list[DecisionCommitFrame]:
        """One frame of readings in; the questions that settled on it out."""
        commits = []
        for result in results:
            question = self._questions.get(result.get("id"))
            options = result.get("options") or []
            if not question or not options:
                continue
            # Indexed, not `.get(…, 0)`: a ready reading scores every option, and
            # defaulting the one read while the next line indexes it would pick an
            # arbitrary option here and fail a line later.
            best = max(options, key=lambda option: option["probability"])
            item = self._state.setdefault(question.id, {"leading": None, "commit": None})
            if best["probability"] < self._bar:
                item["leading"] = None
                continue
            if not item["leading"] or item["leading"]["option"] != best["id"]:
                item["leading"] = {"option": best["id"], "since": audio_ms}
            if audio_ms - item["leading"]["since"] < self._dwell_ms:
                continue
            if item["commit"] and item["commit"]["option"] == best["id"]:
                continue
            flip = item["commit"] is not None
            if flip:
                self.flips += 1
            item["commit"] = {"option": best["id"], "probability": best["probability"], "audio_ms": audio_ms}
            commits.append(
                DecisionCommitFrame(
                    question=question.id,
                    option=best["id"],
                    text=best.get("text", best["id"]),
                    probability=best["probability"],
                    audio_ms=audio_ms,
                    flip=flip,
                    call=question.call(best["id"]),
                )
            )
        return commits


class DecisionGate(FrameProcessor):
    """Readings in, commitments out. Everything else passes through.

    The gate starts over on each user turn: a question answered on the last
    sentence is asked again on this one.

    Args:
        questions: The authored questions with what each answer calls.
        bar: The probability an option has to reach.
        dwell_ms: How long, on the audio clock, it has to hold there.
    """

    def __init__(self, questions: list[Question], *, bar: float = 0.6, dwell_ms: int = 250, **kwargs):
        super().__init__(**kwargs)
        self._gates = Gates(questions, bar=bar, dwell_ms=dwell_ms)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, DecisionReadingFrame):
            await self.push_frame(frame, direction)
            for commit in self._gates.read(frame.results, frame.audio_ms):
                await self.push_frame(commit, direction)
        elif isinstance(frame, (ProposedUserStartedSpeakingFrame, UserStartedSpeakingFrame)):
            self._gates.reset()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)
