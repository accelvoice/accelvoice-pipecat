"""Accelvoice for Pipecat: an STT stage that also decides.

    from pipecat_accelvoice import AccelvoiceSTTService, DecisionGate, EarlyContext, Question

    stt = AccelvoiceSTTService(questions=[q.authored() for q in QUESTIONS])
    gate = DecisionGate(QUESTIONS, bar=0.6, dwell_ms=250)
    early = EarlyContext(tools=TOOLS, instruction=instruction)
    Pipeline([transport.input(), stt, gate, early, user_aggregator, llm, tts, ...])
"""

from .context import Call, EarlyContext
from .frames import DecisionCommitFrame, DecisionReadingFrame
from .gate import DecisionGate, Gates, Question
from .stt import AccelvoiceSTTService, AccelvoiceSTTSettings

__all__ = [
    "AccelvoiceSTTService",
    "AccelvoiceSTTSettings",
    "Call",
    "DecisionCommitFrame",
    "DecisionGate",
    "DecisionReadingFrame",
    "EarlyContext",
    "Gates",
    "Question",
]
