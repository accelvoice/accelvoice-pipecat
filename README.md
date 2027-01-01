# pipecat-accelvoice

[Accelvoice](https://accelvoice.io) for [Pipecat](https://github.com/pipecat-ai/pipecat):
an STT service that also decides, and the two processors that act on a
decision before the caller has finished the sentence.

A cascade — STT, then an LLM, then TTS — can only start thinking when the
caller stops. The transcript is not finished until then, so the tool call
the answer depends on is not even requested until then, and the caller waits
through all of it: recognizer drain, one model round trip to ask for the
tool, the tool itself, a second model round trip to use the result.

Accel1 reads the **audio** and answers an authored question
several times a second. The answer to *what does this caller need* is usually
settled long before the sentence is. Act on it, and the lookup runs while the
caller is still talking, and the model is handed a filled context when the
turn ends:

```
classic   caller speaking ...........|  drain  model→"call a tool"  tool  model→answer  speak
accel     caller speaking ...........|  drain  model→answer  speak
                       ^ decision    |
                         tool runs here, inside the caller's own sentence
```

## Installation

```sh
uv add pipecat-accelvoice
```

Tested with Pipecat 1.17.0 and `accelvoice` 1.2, on Python 3.11 to 3.13. Needs an Accelvoice server key in
`ACCELVOICE_API_KEY`.

## Usage

```python
from pipecat_accelvoice import AccelvoiceSTTService, DecisionGate, EarlyContext, Question

QUESTIONS = [
    Question(
        id="account",
        question="Is the caller asking about something on their own account?",
        options=[{"id": "yes", "text": "yes"}, {"id": "no", "text": "no"}],
        call=lambda option: ("account_record", {"account_id": caller.account_id}) if option == "yes" else None,
    ),
]

stt = AccelvoiceSTTService(questions=[q.authored() for q in QUESTIONS])
gate = DecisionGate(QUESTIONS, bar=0.6, dwell_ms=250)
early = EarlyContext(tools={"account_record": crm.account_record}, instruction=instruction)
llm = GoogleLLMService(api_key=..., settings=GoogleLLMService.Settings(system_instruction=instruction({})))

pipeline = Pipeline([
    transport.input(),
    stt,                      # where the STT service was
    gate,                     # readings → commitments
    early,                    # commitments → lookups → the instruction
    aggregators.user(),
    llm,
    tts,
    transport.output(),
    aggregators.assistant(),
])
```

Three processors, in the order they sit in the pipeline:

**`AccelvoiceSTTService`** drops into the STT slot. It pushes
`InterimTranscriptionFrame` and `TranscriptionFrame` like any STT service,
so nothing after it changes. It also pushes a `DecisionReadingFrame` several
times a second — every authored question, every option, scored. And because
the API closes a turn when the caller sounds finished, not when they have
merely gone quiet, it proposes the turn boundaries itself and asks the user
aggregator to resolve them (`ExternalUserTurnStrategies`, through the
service's metadata frame). No VAD and no smart-turn model of your own. A
pause in the middle of a thought does not end the turn: speech that resumes
continues the same turn and the same transcript.
Audio is sent at the transport's own rate when it is 8, 16 or 24 kHz, so a
telephone call goes as it is, and at 16 kHz, the rate the model listens at,
otherwise.

With `enable_eager_end_of_turn=True` the reply starts as soon as the API
judges the caller finished, from the transcript so far, about half a second
before the turn closes. The service recommends Pipecat's
`EagerUserTurnStrategies` for it: the completed transcript keeps the reply
when it matches, and speech that goes on withdraws it. It costs an LLM call
on every withdrawn prediction, so it is off by default.

**`DecisionGate`** turns readings into `DecisionCommitFrame`s: one per
question, when an option has cleared the bar and held there for the dwell on
the audio clock, replaced with `flip=True` when the stream changes its mind.
The gate starts over on each user turn.

**`EarlyContext`** runs the tool a commitment names and rewrites the LLM
service's `system_instruction` with the result — an `LLMUpdateSettingsFrame`,
a control frame, so it reaches the model in order ahead of the turn it was
fetched for. The conversation is never touched: the context holds what was
said, the instruction holds what is known. A flip discards the earlier
lookup. When the caller stops while a lookup is still running, the proposed
turn end is held until it lands, and `on_lookup_waited` reports how long —
zero when every lookup finished inside the sentence, which is the point.

### What may be done early

**Only work that is free to discard.** A later reading can overturn an
earlier one, and when it does the new lookup starts and the old result is
thrown away. That is fine for a read. It is not fine for a payment, a
cancellation, a message to a customer, or anything else that cannot be taken
back — no threshold makes it fine.

**Only work whose arguments are already known.** A lookup keyed on the
account that dialled in can start before a word is spoken. A tool keyed on
something the caller is about to say — an order number, a date — has to wait
for that value.

### The question wording is the tool description

Accel1 is given no tool names, no descriptions and no schema: the question
and its option texts are the entire specification, exactly as a
`description` field is for a text model. Ask about what the caller said, not
about what the agent needs — a judgement about what the agent needs is a
harder question than it looks, and pays for itself in commitments that
never come.

## Configuration

`AccelvoiceSTTService(questions, api_key=None, base_url=None, settings=None, enable_eager_end_of_turn=False)`

- `questions` — the authored questions, as the API takes them: up to 10,
  each with 2 to 26 options. A question may be about what the caller said or
  about how they said it.
- `api_key` — read from `ACCELVOICE_API_KEY` when None.

`AccelvoiceSTTService.Settings(questions, messages=[], eagerness=None, window_ms=None, decision_audio=None, updates_interval_ms=250, reset_each_turn=True, interruption_ms=None)` —
runtime-updatable with an `STTUpdateSettingsFrame`. `questions` and
`messages` change on the open session, at most once a second, with changes
made inside that second sent together; any other setting opens a new
session once the caller stops speaking.
`messages` is the conversation the questions are read against: a short
answer such as "yes" means something only next to what it answers. It is the
last six turns at most, as `{"role": "user" | "assistant", "content": str}`,
and each value replaces the last; the API refuses more, with its own error. Nothing of the conversation is sent unless
you send it.
`window_ms` is how much of the most recent audio each decision reading
considers: 2,000 to 60,000; left unset, the API's 30 s stands. The window
slides as audio arrives.
`updates_interval_ms` is how often a decision reading is reported: 250 to
1000, 250 by default, the most often there is.
`decision_audio` is which audio the questions are read on: `"speech"`, the
API's default, reads them only while someone is speaking; `"all"` reads them
on all of the audio, including music and other sounds between speech. Set it
to `"all"` to decide anything about music.
`reset_each_turn` starts each turn's decision readings with no memory of the
audio before it; set it to False and a reading looks back across turns, so an
answer given in one turn can still be read in the next.
`eagerness` is how sure the API must be that the caller has finished before a
pause closes the turn, and how long it holds a pause at most: `"high"` closes
soonest and holds up to 1.5 s, `"medium"` up to 2.5 s, `"low"` up to 4 s;
left unset, the API's own `"auto"` stands, which is `"medium"`. The bar each
one sets is the `threshold` in `on_end_of_turn`: 0.5 for high, 0.6 for medium
and 0.75 for low. `interruption_ms` is how much
sustained speech interrupts the bot while it is speaking, 160 to 480 in
steps of 80; left unset, the API's own 320 stands.
`language`, Pipecat's own setting, is the language to transcribe: a
`Language` or a code, sent as its two letters, or `"auto"` to detect it, the
same as leaving it unset. Each transcript frame carries the language it was
transcribed in.

The session is composed from those settings alone: transcription, decisions
and semantic turn detection, and nothing else. Pipecat's `extra` is not forwarded to it and is
refused rather than ignored, since a key that changes nothing about the
session that runs should say so rather than look as though it worked.

The service reports the bot's own speech to the API as playback, taking it
from the `BotStartedSpeakingFrame` / `BotStoppedSpeakingFrame` the output
transport already emits, because that is what the API's interruption logic
reads. When the API ends a session it says why, and the reason decides what
follows. A session that ran out of time or heard nothing for too long is
replaced at once, with no error: the call outlives it. One the API marks
`retryable`, or a connection that dropped, is reopened once the caller stops
speaking, after a backoff, and no sooner than the API's `Retry-After`. A refusal that will repeat — a spent quota, a key
or account refused — and a session that will not stay up are reported as
permanent failures, so a `ServiceSwitcher` can move off it.

`DecisionGate(questions, bar=0.6, dwell_ms=250)` — two numbers because they are
not worth the same: a higher bar makes a commitment a little more often
right and a good deal rarer. A dwell buys more than a higher bar.

`EarlyContext(tools, instruction, wait_cap_ms=3000)` — `tools` maps a name
to an async callable taking the arguments; `instruction` builds the whole
instruction from `{tool name: result}`, so every rewrite is one function of
one dict.

Events: `stt.on_end_of_turn(status, probability, threshold, audio_ms)`;
`early.on_tool_started(call)`, `on_tool_finished(call)`,
`on_context_updated(because, instruction)`, `on_lookup_waited(ms)`.

## Example

`examples/early_context.py` runs one recording through the pipeline above
with one question and one lookup, and prints when the lookup started, when
the instruction was rewritten, and the answer:

```sh
export ACCELVOICE_API_KEY=... GEMINI_API_KEY=...
uv add pipecat-accelvoice "pipecat-ai[google]"
python examples/early_context.py caller.wav
```

## Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

`test_resilience.py` covers what a quiet call never reaches: a session that
went away and has to be reopened, giving up when it will not stay up, the
playback the API reads while deciding an interruption, and a turn abandoned
mid-flight. They run against the service's own state.

## About

Maintained by Accelvoice. Full documentation is at
[accelvoice.io/docs/pipecat](https://accelvoice.io/docs/pipecat). Apache-2.0,
the same licence as the SDK it wraps.
