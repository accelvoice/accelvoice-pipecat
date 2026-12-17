"""The frames Accelvoice adds to a Pipecat pipeline.

A cascade's STT stage emits one kind of thing: text. Accel1 also
reads the audio and answers authored questions on every frame, before the
first word is recognized, so the service that replaces STT has a second
output — and these two frames are it.

Both are data frames, so they stay ordered against the transcription frames
around them: a commitment arrives in the pipeline at the same place in the
sentence it was made.
"""

from dataclasses import dataclass, field
from typing import Any

from accelvoice.events import DecisionResult
from pipecat.frames.frames import DataFrame


@dataclass
class DecisionReadingFrame(DataFrame):
    """One frame of readings: every authored question, every option, scored.

    Parameters:
        results: As the API reports them — one entry per question, each with
            its options and their probabilities.
        audio_ms: Where in the audio the reading was made, measured on the
            audio actually sent. A dwell counted on wall time would measure
            the network, not the speech.
    """

    results: list[DecisionResult]
    audio_ms: int


@dataclass
class DecisionCommitFrame(DataFrame):
    """One question settled: an option cleared the bar and held for the dwell.

    Parameters:
        question: The authored question's id.
        option: The option that won.
        text: That option's text, for logs.
        probability: Its probability at the moment of commitment.
        audio_ms: Where in the audio it was made.
        flip: True when this replaces an earlier commitment on the same
            question. Whatever the earlier one started is now free to discard.
        call: The tool this commitment calls, as ``(name, arguments)``, or
            None when the answer calls nothing.
    """

    question: str
    option: str
    text: str
    probability: float
    audio_ms: int
    flip: bool = False
    call: tuple[str, dict[str, Any]] | None = field(default=None)
