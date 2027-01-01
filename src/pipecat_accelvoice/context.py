"""Act on a decision before the turn ends.

A commitment names a tool. This processor runs it while the caller is still
talking and writes the result into the model's instruction, so that when the
turn closes the model is handed a filled context and answers in one round —
no round trip to ask for the tool, none to use its result.

Two rules, both from the early-decision benchmark:

- **Only work that is free to discard.** A later reading can overturn an
  earlier one, and when it does this processor starts the new lookup and
  throws the old result away. Fine for a read; not fine for a payment, a
  cancellation or a message to a customer, and no threshold makes it fine.
- **Only work whose arguments are already known.** A lookup keyed on the
  account that dialled in can start before a word is spoken. One keyed on
  something the caller is about to say has to wait for that value.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMUpdateSettingsFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import LLMSettings

from .frames import DecisionCommitFrame

Tool = Callable[[dict[str, Any]], Awaitable[Any]]
Instruction = Callable[[dict[str, Any]], str]


@dataclass
class Call:
    """One tool call made because one question said so."""

    name: str
    args: dict[str, Any]
    started_audio_ms: int
    started_wall: float
    done_wall: float | None = None
    result: Any = None
    task: asyncio.Task | None = field(default=None, repr=False)

    @property
    def pending(self) -> bool:
        return self.done_wall is None


class EarlyContext(FrameProcessor):
    """Run the tools a commitment names, and keep the instruction up to date.

    The instruction is the LLM service's ``system_instruction`` setting, and
    every rewrite is an ``LLMUpdateSettingsFrame`` — a control frame, so it
    reaches the model in order, ahead of the turn it was fetched for. The
    conversation itself is never touched: the context holds what was said,
    the instruction holds what is known.

    Args:
        tools: Tool name to an async callable taking the arguments. Read-only
            lookups only, for the reason above.
        instruction: Builds the model's instruction from what has been
            fetched so far — ``{tool name: result}`` — so the rewrite is one
            function of one dict and never a string edit. Give the LLM
            service ``instruction({})`` to start from.
        wait_cap_ms: How long the turn may be held open for a lookup still in
            flight when the caller stops. A lookup that started inside the
            sentence usually lands before it ends; this is the cost when it
            does not, and it is measured and reported.

    Events:
        on_tool_started(call): a lookup began.
        on_tool_finished(call): its result is in.
        on_context_updated(because, instruction): the instruction changed.
        on_lookup_waited(ms): the turn end waited for a lookup still running.
    """

    def __init__(self, *, tools: dict[str, Tool], instruction: Instruction, wait_cap_ms: int = 3000, **kwargs):
        super().__init__(**kwargs)
        self._tools = tools
        self._instruction = instruction
        self._wait_cap_ms = wait_cap_ms
        self._calls: dict[str, Call] = {}
        self._current = instruction({})
        self._register_event_handler("on_tool_started")
        self._register_event_handler("on_tool_finished")
        self._register_event_handler("on_context_updated")
        self._register_event_handler("on_lookup_waited")

    @property
    def calls(self) -> dict[str, Call]:
        """What this turn has fetched, and what it is still fetching."""
        return self._calls

    def fetched(self) -> dict[str, Any]:
        return {name: call.result for name, call in self._calls.items() if not call.pending}

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, DecisionCommitFrame):
            await self.push_frame(frame, direction)
            if frame.call:
                await self._fire(frame.call[0], frame.call[1], frame.audio_ms)
        elif isinstance(frame, (ProposedUserStartedSpeakingFrame, UserStartedSpeakingFrame, InterruptionFrame)):
            # An interruption ends the turn these lookups were for as surely as
            # a new one does: whatever they fetched is for an answer nobody is
            # waiting on, and leaving it in the instruction would hand it to the
            # next turn as if it had been fetched for that one.
            await self._reset()
            await self.push_frame(frame, direction)
        elif isinstance(frame, ProposedUserStoppedSpeakingFrame):
            await self._wait_for_pending()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def cleanup(self):
        await super().cleanup()
        for call in self._calls.values():
            if call.task and not call.task.done():
                await self.cancel_task(call.task)

    async def _reset(self):
        """A new turn fetches its own context; the last turn's leaves the prompt."""
        for call in self._calls.values():
            if call.task and not call.task.done():
                await self.cancel_task(call.task)
        self._calls = {}
        await self._rewrite("new turn")

    async def _fire(self, name: str, args: dict[str, Any], audio_ms: int):
        existing = self._calls.get(name)
        if existing and existing.args == args:
            return
        if name not in self._tools:
            # A commitment the pipeline cannot act on is a wiring mistake, and
            # a warning in a log is where it would hide for good.
            await self.push_error(f"a commitment named a tool this pipeline does not have: {name}")
            return
        if existing and existing.task and not existing.task.done():
            # A flip discards work, which is the whole reason only read-only
            # calls belong here: the cost of being early and wrong is one
            # wasted read.
            await self.cancel_task(existing.task)
        call = Call(name=name, args=args, started_audio_ms=audio_ms, started_wall=time.monotonic())
        self._calls[name] = call
        call.task = self.create_task(self._run(call), f"{self}::{name}")
        await self._call_event_handler("on_tool_started", call)

    async def _run(self, call: Call):
        try:
            call.result = await self._tools[call.name](call.args)
        except Exception as failed:  # noqa: BLE001 - a lookup that fails is a turn without it, not a dead pipeline
            await self.push_error(f"{call.name} failed: {failed}", exception=failed)
            self._calls.pop(call.name, None)
            return
        call.done_wall = time.monotonic()
        await self._call_event_handler("on_tool_finished", call)
        await self._rewrite(f"{call.name} came back")

    async def _rewrite(self, because: str):
        """Every change to the instruction goes through the one function that builds it."""
        instruction = self._instruction(self.fetched())
        if instruction == self._current:
            return
        self._current = instruction
        await self.push_frame(LLMUpdateSettingsFrame(delta=LLMSettings(system_instruction=instruction)))
        await self._call_event_handler("on_context_updated", because, instruction)

    async def _wait_for_pending(self):
        """Hold the turn end until the lookups it started have landed.

        Zero when every lookup finished while the caller was still talking,
        which is the point of the exercise.
        """
        pending = [call.task for call in self._calls.values() if call.pending and call.task]
        if not pending:
            return
        started = time.monotonic()
        _, late = await asyncio.wait(pending, timeout=self._wait_cap_ms / 1000)
        waited_ms = round((time.monotonic() - started) * 1000)
        for _ in late:
            logger.warning(f"{self}: a lookup was still running {waited_ms} ms after the turn ended; answering without it")
        await self._call_event_handler("on_lookup_waited", waited_ms)
