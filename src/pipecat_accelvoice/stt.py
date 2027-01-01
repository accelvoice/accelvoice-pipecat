"""Accelvoice as a Pipecat STT service.

Drop it in where the STT service was. It emits the frames every STT service
emits — interim and final ``TranscriptionFrame``s — so nothing after it in
the pipeline changes. On top of that it emits what no STT service can:

- ``DecisionReadingFrame`` — the model's answer to every authored
  question, several times a second, before the first word is recognized.
- The turn itself. The API closes a turn when the caller sounds finished, not
  when they have merely gone quiet, so this service proposes turn boundaries
  and asks the user aggregator to resolve them
  (``ExternalUserTurnStrategies``) instead of leaving the turn to a VAD and a
  silence timeout. With ``enable_eager_end_of_turn`` it also reports the
  moment the caller sounds finished, a little before the turn closes, so the
  reply can be started from it.

One socket to ``/v1/realtime`` carries all three: transcription, decisions and
turns. Audio goes to the API at the transport's own rate when the API takes
it (8, 16 or 24 kHz), and at 16 kHz, the rate the model listens at, otherwise.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Literal

from accelvoice import PCM_SAMPLE_RATES, AccelvoiceClient, APIError
from accelvoice.errors import SESSION_ENDED_CODES
from accelvoice.events import DecisionUpdated, EndOfTurnUpdated, RealtimeServerEvent
from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    STTMetadataFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.turns.eager_end_of_turn_mixin import EagerEndOfTurnSTTServiceMixin
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.network import QuickFailureTracker, exponential_backoff_time
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given

from .frames import DecisionReadingFrame

# How long a pipeline that is ending waits for the session's receipt.
RECEIPT_WAIT_S = 2.0

# The rate the model listens at. Audio the API takes at another rate is
# resampled to it on the server, so audio at none of the API's rates is sent
# at this one rather than resampled twice.
MODEL_RATE = 16000
# What an open session takes in place. Anything else is fixed when it opens.
LIVE_SETTINGS = frozenset({"questions", "messages"})
# How long the event stream may stay quiet before it counts as dropped. A call
# can be silent for minutes while the session is healthy, and a socket that
# really goes away ends the stream on its own, so this only bounds the
# pathological case.
EVENT_WAIT_S = 24 * 3600.0


@dataclass
class AccelvoiceSTTSettings(STTSettings):
    """Settings for :class:`AccelvoiceSTTService`.

    Every field here can be changed while the pipeline runs, with an
    ``STTUpdateSettingsFrame``; the service opens a new session with them
    once the caller stops speaking.

    Parameters:
        questions: The authored questions, as the API takes them: ``id``,
            ``question`` and ``options`` each. Up to 10 on one session.
        eagerness: How sure the API must be that the caller has finished
            before a pause closes the turn, and how long it holds a pause at
            most: ``"high"`` closes soonest and holds up to 1.5 s,
            ``"medium"`` up to 2.5 s, ``"low"`` waits for more certainty and
            holds up to 4 s. ``"auto"`` is ``"medium"``. None, the default,
            leaves it to the API. Higher buys earlier turns and risks ending
            one in the middle of a thought. The bar each one sets comes back
            as ``threshold`` in ``on_end_of_turn``: 0.5 for high, 0.6 for
            medium and 0.75 for low.
        window_ms: How much of the most recent audio each decision reading
            considers: 2,000 to 60,000. None, the default, leaves it to the
            API, which looks back 30 s. The window slides as audio arrives;
            with ``reset_each_turn`` it also starts afresh at each turn.
        updates_interval_ms: How often a decision reading is reported: 250 to
            1000. 250, the default, is the most often there is.
        decision_audio: Which audio the questions are read on. ``"speech"``
            reads them only while someone is speaking. ``"all"`` reads them on
            all of the audio, including music and other sounds between speech:
            set it for a question about anything other than the voice. None,
            the default, leaves it to the API, whose default is ``"speech"``.
        reset_each_turn: Whether each turn's decision readings start with no
            memory of the audio before it. True, the default, suits an agent:
            a reading answers for the turn that is open, and what earlier
            turns needed is already in the conversation. False lets a reading
            look back across turns, so an answer given in one turn can still
            be read in the next.
        interruption_ms: How much sustained speech interrupts the bot while it
            is speaking, 160 to 480 in steps of 80. Only read while playback is
            active, which the service reports from the bot's own speech.
        messages: The conversation the questions are read against, as
            ``{"role": "user" | "assistant", "content": str}``: its last six
            turns at most, as they now stand. Each value replaces the last.
            Nothing of the conversation is sent unless it is set here.

    Questions and messages change on the open session, at most once a second;
    a change to anything else opens a new session once the caller stops
    speaking.
    """

    questions: list[dict[str, Any]] | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    eagerness: Literal["low", "medium", "high", "auto"] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    window_ms: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    updates_interval_ms: int | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    decision_audio: Literal["speech", "all"] | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    reset_each_turn: bool | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    interruption_ms: int | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    messages: list[dict[str, str]] | NotGiven = field(default_factory=lambda: NOT_GIVEN)


def session_config(
    questions: list[dict[str, Any]],
    *,
    rate: int,
    eagerness: str | None,
    interval_ms: int,
    window_ms: int | None = None,
    decision_audio: str | None = None,
    reset_each_turn: bool = True,
    interruption_ms: int | None = None,
    language: str | None = None,
    messages: list[dict[str, str]] | None = None,
) -> dict:
    """The session, in v1's shape: transcription, decisions and turn detection.

    Each of the three is off until it is named, so each is named: the
    service composes the session field by field, and what the API can do
    beyond that is neither asked for nor relied upon.

    Semantic turn detection is what closes a turn. A pause closes it only
    when the end-of-turn reading says the caller has finished; a pause in the
    middle of a thought is held open, and speech that resumes continues the
    same turn and the same transcript. This service acts on none of that
    itself: it proposes the turn closed when the API says the item is.

    Turn detection is the one place end of turn is set. Semantic detection is
    also what makes the API report its end-of-turn reading.

    Interim results are what make an interim transcript interim. Without them the
    API sends a turn's text only as it closes the turn, all at once, just
    ahead of the completed transcript.

    With no questions there are no decisions, and the session is asked for
    none.
    """
    session: dict[str, Any] = {
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": rate},
                "transcription": {**({"language": language} if language else {}), "interim_results": True},
                "turn_detection": {
                    "type": "semantic_vad",
                    **({"eagerness": eagerness} if eagerness is not None else {}),
                    **({"interruption_duration_ms": interruption_ms} if interruption_ms is not None else {}),
                },
            },
        },
    }
    if questions:
        session["decisions"] = {"questions": questions, "interval_ms": interval_ms, "reset_each_turn": reset_each_turn}
        if window_ms is not None:
            session["decisions"]["window_ms"] = window_ms
        if decision_audio is not None:
            session["decisions"]["audio"] = decision_audio
        if messages:
            session["decisions"]["messages"] = messages
    return session


class AccelvoiceSTTService(EagerEndOfTurnSTTServiceMixin, STTService):
    """Accel1's realtime interface as the STT stage of a cascade.

    Args:
        questions: The authored questions, as the API takes them. The same
            thing as ``Settings(questions=...)``, named here because a service
            without them has nothing to decide.
        api_key: The server key. Read from ``ACCELVOICE_API_KEY`` when None.
        base_url: Another deployment of the API, or None for the default.
        settings: Runtime-updatable settings; see :class:`AccelvoiceSTTSettings`.
        enable_eager_end_of_turn: Whether to start the reply when the caller
            sounds finished, from the transcript so far, rather than when the
            turn closes about half a second later. The prediction is withdrawn
            if the caller goes on. Off by default: it spends an inference on
            every prediction, including the withdrawn ones.

    Events:
        on_end_of_turn(status, probability, threshold, audio_ms): the
            end-of-turn reading, every time it is reported.
    """

    Settings = AccelvoiceSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        questions: list[dict[str, Any]],
        api_key: str | None = None,
        base_url: str | None = None,
        settings: Settings | None = None,
        enable_eager_end_of_turn: bool = False,
        **kwargs,
    ):
        default_settings = self.Settings(
            model="accel1",
            language=None,
            questions=questions,
            # None leaves the eagerness to the API.
            eagerness=None,
            # None leaves the decision window to the API.
            window_ms=None,
            # None leaves to the API which audio the questions are read on.
            decision_audio=None,
            # A reading every 250 ms, the most often there is.
            updates_interval_ms=250,
            reset_each_turn=True,
            # None leaves the API's own onset in place rather than pinning it.
            interruption_ms=None,
            # Nothing of the conversation unless the application sends it.
            messages=[],
        )
        if settings is not None:
            default_settings.apply_update(settings)
        self._refuse_passthrough(default_settings.extra)
        super().__init__(settings=default_settings, enable_eager_end_of_turn=enable_eager_end_of_turn, **kwargs)

        self._api_key = api_key
        self._base_url = base_url

        self._client: AccelvoiceClient | None = None
        self._connection = None
        self._receive_task: asyncio.Task | None = None
        # Questions and messages changed since the open session was last told,
        # sent together by one task so that the SDK's one-a-second pacing
        # never holds up the pipeline.
        self._update_task: asyncio.Task | None = None
        self._decisions_changed = asyncio.Event()
        self._changed: set[str] = set()
        # Whether the open session was opened with questions. One opened
        # without them has no decisions to change in place: adding questions
        # to it opens a new session, so that every decision setting is sent
        # rather than left to the API's defaults.
        self._open_has_decisions = False
        # Whether this service closed the socket, so the receive loop can tell
        # a teardown from a session that went away under it.
        self._closing = False
        self._connected_at: float | None = None
        self._failures = QuickFailureTracker()
        # Whether the bot is speaking. The service reports it so the API's own
        # interruption logic knows audio is playing; without it the caller's
        # speech is judged as if nothing were being said to them.
        self._playback = False
        # Features already reported as unavailable, so one that fails on every
        # frame of audio is said once rather than fifty times a second.
        self._failed_features: set[str] = set()

        # The audio clock: what has been sent, in milliseconds. v1 stamps no
        # event with a position, and the gate downstream needs one.
        self._audio_ms = 0.0
        self._turn_open = False
        # Whether the server has already closed the item on its own, which it
        # does under semantic turn detection: a commit sent after that is
        # refused as having nothing to commit.
        self._committed = False
        # The open turn's latest interim, and whether the API has judged the
        # caller finished: together, the eager end of turn.
        self._interim = ""
        self._finished = False
        # Whether this service sent a commit that has not been answered. The
        # service refusing one it has already performed is the only error this
        # service does not report, and only while this is true.
        self._commit_sent = False

        self._register_event_handler("on_end_of_turn")

    # -- what the pipeline is told about this service -------------------------

    @staticmethod
    def _refuse_passthrough(extra: Any):
        """`extra` reaches nothing here, so say so rather than drop it.

        Pipecat's base settings carry an ``extra`` for services that forward
        unknown keys to their provider. This service does not: it composes a
        session from the named settings alone, so a key put
        there changes nothing about the session that runs. Accepting it and
        ignoring it would be the quietest possible way to refuse it.
        """
        if extra and is_given(extra):
            raise ValueError(
                f"AccelvoiceSTTService does not forward `extra` to the session, so {sorted(extra)} "
                "would be ignored. Its session is composed from the named settings alone; anything "
                "not among them is deliberately not configurable here."
            )

    @property
    def send_sample_rate(self) -> int:
        """The transport's own rate when the API takes it, else the model's."""
        return self.sample_rate if self.sample_rate in PCM_SAMPLE_RATES else MODEL_RATE

    @property
    def supports_ttfs(self) -> bool:
        """The server closes the turn, so there is no speech-end-to-final gap to size."""
        return False

    def service_metadata_frame(self) -> STTMetadataFrame:
        """Ask the user aggregator to resolve the turns this service proposes,
        and with eager end of turn on, to answer its predictions too."""
        frame = super().service_metadata_frame()
        frame.user_turn_strategies = self.eager_user_turn_strategies(
            enable_interruptions=True
        ) or ExternalUserTurnStrategies()
        return frame

    def can_generate_metrics(self) -> bool:
        return True

    def _session(self) -> dict:
        interruption_ms = self._settings.interruption_ms
        window_ms = self._settings.window_ms
        decision_audio = self._settings.decision_audio
        return session_config(
            assert_given(self._settings.questions),
            rate=self.send_sample_rate,
            messages=assert_given(self._settings.messages),
            eagerness=self._settings.eagerness if is_given(self._settings.eagerness) else None,
            interval_ms=assert_given(self._settings.updates_interval_ms),
            window_ms=window_ms if is_given(window_ms) else None,
            decision_audio=decision_audio if is_given(decision_audio) else None,
            reset_each_turn=assert_given(self._settings.reset_each_turn),
            interruption_ms=interruption_ms if is_given(interruption_ms) and interruption_ms is not None else None,
            # Pipecat's own `language` setting, as the two-letter code the API takes.
            language=str(language).split("-")[0].lower() if (language := self._settings.language) and is_given(language) else None,
        )

    async def _update_settings(self, delta: Settings) -> dict[str, Any]:
        """Apply a delta: questions and messages on the open session, anything
        else by opening a new one."""
        if delta.extra and is_given(delta.extra):
            # Same refusal as at construction, but a running pipeline is no
            # place to raise: the frame that carried this is already in flight.
            await self.push_error(
                f"`extra` is not forwarded to the session, so {sorted(delta.extra)} was ignored."
            )
        changed = await super()._update_settings(delta)
        session_fields = LIVE_SETTINGS | {"eagerness", "window_ms", "decision_audio", "updates_interval_ms", "reset_each_turn", "interruption_ms", "language"}
        touched = changed.keys() & session_fields
        if not (self._connection and touched):
            return changed
        if touched <= LIVE_SETTINGS and self._open_has_decisions and self._settings.questions:
            self._changed |= touched
            self._decisions_changed.set()
        else:
            # Anything but the decisions is fixed once audio has started, and
            # a session opened without questions has no decisions to change:
            # giving it some in place would leave every other decision setting
            # at the API's defaults. So these mean a new session, which the
            # base class opens once the caller stops speaking.
            await self._request_reconnect()
        return changed

    # -- lifecycle ------------------------------------------------------------

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        await self._finish_session()
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    async def cleanup(self):
        await super().cleanup()
        await self._disconnect()

    async def _connect(self):
        self._closing = False
        kwargs = {"base_url": self._base_url} if self._base_url else {}
        self._client = AccelvoiceClient(api_key=self._api_key, **kwargs)
        await self._client.__aenter__()
        # Awaited, not entered: the service owns the connection for its whole
        # life and closes it in _disconnect, so there is no block for it to
        # live inside.
        self._connection = await self._client.connect_realtime(session=self._session())
        self._open_has_decisions = bool(self._settings.questions)
        self._connected_at = time.monotonic()
        logger.debug(f"{self}: connected, session {self._connection.session_id}")
        self._receive_task = self.create_task(self._receive(), f"{self}::receive")
        # A new session starts with the settings as they stand.
        self._changed.clear()
        self._decisions_changed.clear()
        self._update_task = self.create_task(self._update_decisions(self._connection), f"{self}::update")
        await self._call_event_handler("on_connected")

    async def _update_decisions(self, connection):
        """Tell the open session what changed: the questions, the messages, or both.

        Changes made while one is waiting for the API's one-a-second allowance
        go together, as they stand when it is sent.
        """
        while True:
            await self._decisions_changed.wait()
            self._decisions_changed.clear()
            changed, self._changed = self._changed, set()
            decisions: dict[str, Any] = {}
            if "questions" in changed:
                decisions["questions"] = self._settings.questions
            if "messages" in changed:
                decisions["messages"] = self._settings.messages
            try:
                await connection.update_session({"decisions": decisions})
            except Exception as failed:  # noqa: BLE001 - reported below, or carried to the next session
                if connection.closed:
                    # The session is gone and the receive loop is replacing
                    # it. The new one opens with the settings as they stand,
                    # this change included.
                    self._changed |= changed
                    return
                await self.push_error(f"could not update the decisions: {failed}", exception=failed)

    async def _finish_session(self):
        """Ask for the session's receipt and read it before the socket closes.

        The receipt is the one place the API says a decision was lost in a
        session that otherwise completed, and it is sent only when asked for.
        A pipeline that ends on purpose asks; one that is cancelled does not
        wait. The wait is bounded: a receipt that does not come is not worth
        holding a finished call open for.
        """
        if not (self._connection and self._receive_task) or self._connection.closed:
            return
        self._closing = True
        try:
            await self._connection.finish_session()
            await asyncio.wait_for(asyncio.shield(self._receive_task), timeout=RECEIPT_WAIT_S)
        except asyncio.TimeoutError:
            logger.debug(f"{self}: no receipt within {RECEIPT_WAIT_S} s; closing without it")
        except Exception as failed:  # noqa: BLE001 - the session is ending either way
            logger.debug(f"{self}: could not ask for the receipt: {failed}")

    async def _disconnect(self):
        """Idempotent: every lifecycle hook ends here, and ending twice costs nothing."""
        self._closing = True
        if self._update_task:
            await self.cancel_task(self._update_task)
            self._update_task = None
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        if self._connection:
            await self._connection.close()
            self._connection = None
        if self._client:
            await self._client.close()
            self._client = None
            await self._call_event_handler("on_disconnected")

    async def _do_reconnect(self):
        """Open a new session in place of one that went away.

        The base class calls this inside its reconnecting guard, where the
        audio arriving meanwhile is buffered and replayed after. A new session
        knows nothing of the turn that was open on the old one, so the turn is
        dropped rather than carried across: whatever the caller said while the
        socket was down is gone, and saying so with a fresh turn is honester
        than stitching two halves together.
        """
        await self._disconnect()
        self._turn_open = False
        self._committed = False
        self._commit_sent = False
        self._failed_features.clear()
        await self._cancel_eager_end_of_turn()
        self._interim, self._finished = "", False
        await self._connect()

    async def _handle_session_ended(self, ended: APIError):
        """The API ended the session and said why: act on the reason it gave.

        The error decides, not the close code: 4403 closes both a lapsed
        lease, which a new session fixes, and a suspended account, which
        nothing here fixes.

        - A session that ran out of time or heard nothing for too long ended
          the way sessions end (``session_ended``). The call is not over, so a
          new one opens at once and nobody is told an error happened.
        - One the API marks ``retryable`` may not recur: a new one opens after
          a backoff, no sooner than the API's ``retry_after``, and enough of
          these in a row give up.
        - Anything else, such as a spent quota or a refused key, fails the
          same way on every attempt, so it is reported as permanent at once.
        """
        if self._closing:
            return
        if ended.session_ended:
            self._receive_task = None
            logger.info(f"{self}: the session ended ({ended.code}); opening a new one")
            await self._request_reconnect()
        elif ended.retryable:
            await self._handle_stream_ended(str(ended), ended, retry_after=ended.retry_after)
        else:
            self._receive_task = None
            logger.error(f"{self}: the API ended the session: {ended}")
            await self.push_error(error_msg=str(ended), exception=ended, force_treat_as_permanent=True)

    async def _handle_stream_ended(
        self, reason: str, exception: Exception | None = None, *, retry_after: float | None = None
    ):
        """The event stream ended on its own: reconnect, unless we closed it.

        Giving up is its own outcome. A session that fails to stay up several
        times in a row is not waiting on a longer backoff — a key the service
        refuses, or an account without access, fails exactly as fast on
        the tenth attempt as the first — so the tracker stops the cycle and
        the error is pushed as permanent, which is what lets a
        ``ServiceSwitcher`` move off this service.
        """
        if self._closing:
            return
        # This runs inside the receive task, so clear it before the reconnect
        # tears the connection down: a task cannot cancel itself, and leaving
        # the handle behind makes the teardown try.
        self._receive_task = None
        uptime = time.monotonic() - (self._connected_at or time.monotonic())
        logger.warning(f"{self}: realtime stream ended after {uptime:.1f}s ({reason}); reconnecting")
        await self._call_event_handler("on_connection_error", reason)
        if self._failures.record(uptime).should_give_up:
            await self.push_error(
                error_msg=f"the realtime session failed to stay up {self._failures.max_consecutive_failures}"
                f" times in a row ({reason})",
                exception=exception,
                force_treat_as_permanent=True,
            )
            return
        delay = max(exponential_backoff_time(self._failures.count), retry_after or 0)
        if delay:
            await asyncio.sleep(delay)
        # Deferred until the caller stops speaking, since a reconnect in the
        # middle of a sentence throws away the half of it already sent.
        await self._request_reconnect()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Tell the API when the bot is speaking.

        The API decides an interruption from sustained speech during playback,
        and it only knows playback is active if we say so. Pipecat already
        knows: the output transport reports the bot's own speech, so the two
        signals are wired together here rather than left to the application.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            await self._set_playback(True)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._set_playback(False)

    async def _feature_failed(self, feature: str, error: dict[str, Any] | None):
        """A feature said it is not working. Say so, once per feature.

        A feature that fails silently is worse than noisy: the pipeline would
        read it afterwards as a caller who said nothing. Reported once for as
        long as it stays down, and again if it recovers and fails afresh.
        """
        if feature in self._failed_features:
            return
        self._failed_features.add(feature)
        detail = (error or {}).get("message") or (error or {}).get("code") or "no reason given"
        await self.push_error(f"{feature} is not available: {detail}")

    async def _set_playback(self, active: bool):
        if self._playback == active or not self._connection:
            return
        self._playback = active
        try:
            await self._connection.set_playback(active)
        except Exception as failed:  # noqa: BLE001 - playback state is not worth a dead call
            logger.warning(f"{self}: could not report playback {active}: {failed}")

    async def end_turn(self) -> bool:
        """Close the turn now, because a person said it is over.

        The end-of-turn reading is a judgement, not a silence timer, and a
        sentence that sounds unfinished can hold it under the bar for as long
        as the room stays quiet. This commits the open item at once; the
        completed transcript that answers it closes the turn as usual. Returns
        False when there is no open turn to close.
        """
        if not (self._connection and self._turn_open) or self._committed:
            return False
        self._commit_sent = True
        await self._connection.commit_audio()
        return True

    # -- audio in ---------------------------------------------------------------

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send one frame of audio at the send rate. Everything comes back on the socket.

        Audio that arrives while the session is down is dropped here and not
        reported: the base class buffers and replays what it can across a
        reconnect, and a frame every 20 ms would otherwise push fifty error
        frames a second at a pipeline that has already been told the stream
        went away.
        """
        if self._connection and not self._closing:
            self._audio_ms += len(audio) * 500 / self.send_sample_rate
            try:
                await self._connection.append_audio(audio)
            except Exception as failed:  # noqa: BLE001 - the receive loop reports the session itself
                logger.trace(f"{self}: dropped a frame, the session is not open: {failed}")
        yield None

    # -- events out -------------------------------------------------------------

    async def _receive(self):
        try:
            async for event in self._connection.events(timeout_s=EVENT_WAIT_S):
                await self._on_event(event)
        except APIError as ended:
            await self._handle_session_ended(ended)
        except Exception as failed:  # noqa: BLE001 - the socket is the whole service
            await self._handle_stream_ended(str(failed), failed)
        else:
            # The generator returning means the socket closed. If we did not
            # ask for that, the session is gone and the call still needs one.
            logger.debug(f"{self}: realtime stream closed")
            await self._handle_stream_ended("the service closed the session")

    async def _on_event(self, event: RealtimeServerEvent):
        kind = event.get("type")
        audio_ms = round(self._audio_ms)

        if kind == "input_audio_buffer.speech_started":
            self._turn_open = True
            self._committed = False
            self._commit_sent = False
            # A feature that recovers and fails again is worth hearing about
            # again; this is the boundary to forget the last complaint on.
            self._failed_features.clear()
            await self._cancel_eager_end_of_turn()
            self._interim, self._finished = "", False
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)

        elif kind == "input_audio_buffer.committed":
            self._committed = True
            self._commit_sent = False

        elif kind == "accelvoice.decision.updated":
            # The event reports the reading twice: at the top level, which is
            # the API's own shape, and under `data`, an uncontracted echo of
            # what the model wrote. The server will forward `data` as an object
            # with results, as a bare list, or not at all, so its shape is
            # promised to nobody and it is in no SDK type; `status` and
            # `results` at the top level are the contract. Read the contract.
            reading: DecisionUpdated = event
            if reading.get("status") == "ready":
                await self.push_frame(DecisionReadingFrame(results=reading.get("results") or [], audio_ms=audio_ms))

        elif kind == "conversation.item.input_audio_transcription.failed":
            await self._feature_failed("transcription", event.get("error"))

        elif kind == "accelvoice.session.finished":
            # The receipt names every feature. A session that finished failed is
            # the plainest statement the service makes that it was not doing
            # the job, and it is the last thing said on the socket. A session
            # that completed can still name a feature as failed: a decision the
            # model could not compute is skipped while the call runs, and
            # this is where the API says that some were.
            features = event.get("features") or {}
            failed = [name for name, state in features.items() if state == "failed"]
            if event.get("status") == "failed":
                await self.push_error(
                    "the service reported the session as failed"
                    + (f": {', '.join(failed)} unavailable" if failed else ""),
                    fatal=True,
                )
            elif "decisions" in failed:
                await self.push_error("the session completed, but at least one decision reading was lost in it")
            elif failed:
                await self.push_error(f"the session completed, but reported as failed: {', '.join(failed)}")

        elif kind == "accelvoice.end_of_turn.updated":
            turn: EndOfTurnUpdated = event
            status = turn.get("status")
            # The API judges the caller finished a little before the turn's
            # transcript is complete. Saying so now lets the reply start; the
            # completed transcript confirms it, and speech that goes on
            # withdraws it.
            finished = status == "eot"
            if self._turn_open and finished != self._finished:
                self._finished = finished
                if not finished:
                    await self._cancel_eager_end_of_turn()
                elif _is_whole(self._interim):
                    await self._push_eager_end_of_turn(self._interim, user_id=self._user_id)
            await self._call_event_handler(
                "on_end_of_turn", status, turn.get("probability"), turn.get("threshold"), audio_ms
            )

        elif kind == "accelvoice.transcript.updated":
            # An interim carries the whole turn so far and replaces the last
            # one. It can be cut mid-word, which it marks with a trailing
            # hyphen. The transcript's deltas are not read: they arrive
            # together as the turn closes, with nothing interim about them.
            text = event.get("text") or ""
            if not event.get("final") and text.strip():
                self._interim = text
                await self.push_frame(
                    InterimTranscriptionFrame(text, self._user_id, time_now_iso8601(), _language(event))
                )

        elif kind == "conversation.item.input_audio_transcription.completed":
            text = event.get("transcript") or ""
            self._turn_open = False
            self._clear_eager_end_of_turn()
            self._interim, self._finished = "", False
            # The audio streamed for this turn is what the turn is billed on;
            # report it ahead of the transcript it paid for.
            await self.emit_stt_usage_metrics()
            if text.strip():
                await self._handle_transcription(text, True, _language(event))
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

        elif kind == "error":
            error = event.get("error") or {}
            message = error.get("message") or "realtime error"
            # A commit we sent, refused because there was nothing left to
            # commit, is the service agreeing with us rather than failing: the
            # session closes items on its own schedule under semantic VAD, and
            # `_committed` only turns over when its acknowledgment arrives a
            # round trip later, so a turn ended by hand inside that window asks
            # for a state already reached. Narrow on purpose — it counts only
            # against a commit this service actually sent, and anything else
            # the service refuses is still an error.
            if self._commit_sent and error.get("code") == "input_audio_buffer_commit_empty":
                logger.debug(f"{self}: the item was already closed when the commit arrived")
                self._commit_sent = False
                self._committed = True
                return
            # The same reason arrives again as the exception that ends the
            # receive loop, which is where what to do about it is decided. A
            # session's natural end is no error to the pipeline.
            if error.get("code") in SESSION_ENDED_CODES:
                logger.debug(f"{self}: {message}")
                return
            await self.push_error(message)

    @traced_stt
    async def _handle_transcription(self, transcript: str, is_final: bool, language: Language | None):
        """The decoder has caught up with the audio: this is the sentence the model is handed."""
        await self.push_frame(
            TranscriptionFrame(transcript, self._user_id, time_now_iso8601(), language, finalized=True)
        )


def _language(event: dict) -> Language | None:
    """The language the API transcribed in: the one asked for, or the one it detected.

    In auto mode it can change as the caller goes on, so each transcript
    carries its own.
    """
    code = event.get("language")
    return Language(code) if code else None


def _is_whole(interim: str) -> bool:
    """An interim that stops mid-word ends in a hyphen, and no reply should start on half a word."""
    return bool(interim.strip()) and not interim.rstrip().endswith("-")
