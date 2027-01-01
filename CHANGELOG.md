# Changelog

## Unreleased

- A session the API ends is retried only when the API marks the error
  `retryable`, and no sooner than its `Retry-After`. A `concurrency_limit` is
  no longer retried: it is reported as permanent at once.
- Questions given to a session that was opened without any now open a new
  session, so the other decision settings (`window_ms`,
  `updates_interval_ms`, `decision_audio`, `reset_each_turn`) are sent with
  them instead of falling back to the API's defaults.
- A quiet call no longer reads as a dropped stream after two minutes of
  silence.
- A questions or messages update the open session refuses is reported as an
  error instead of a log warning. One lost because the session closed is
  sent with the session that replaces it.
- A commitment naming a tool that `EarlyContext` does not have is reported as
  an error instead of a log warning.
- The plugin no longer checks the six-message limit itself: the API refuses
  more messages than it reads, with its own error. A construction with more
  than six no longer raises `ValueError`.

## 1.4.0

- `decision_audio` on `AccelvoiceSTTService.Settings`: which audio the
  questions are read on. `"speech"` reads them only while someone is
  speaking, which is the API's default; `"all"` reads them on all of the
  audio, including music and other sounds between speech. Changing it with an
  `STTUpdateSettingsFrame` opens a new session once the caller stops speaking.

## 1.3.0

- `window_ms` on `AccelvoiceSTTService.Settings`: how much of the most recent
  audio each decision reading considers, 2,000 to 60,000 ms. Left unset, the
  API's 30 s stands. Changing it with an `STTUpdateSettingsFrame` opens a new
  session once the caller stops speaking, as the other session settings do.

## 1.2.0

The first release. Earlier versions were withdrawn before anyone relied on
them. Needs `accelvoice` 1.2. Tested with Pipecat 1.17.0 on Python 3.11 to
3.13.

- `AccelvoiceSTTService`: Accel1's realtime interface in the STT slot.
  Interim transcripts arrive while the caller speaks, each carrying the whole
  turn so far; a final transcript closes the turn when the caller sounds
  finished rather than when they pause. Both carry the language the API
  transcribed in: the one set, or the one it detected. `end_turn()` closes the
  open turn by hand.
- Audio goes at the transport's rate when it is 8, 16 or 24 kHz, and at
  16 kHz otherwise.
- `enable_eager_end_of_turn=True` starts the reply when the API judges the
  caller finished, from the transcript so far, and withdraws it if the caller
  goes on. Off by default.
- The session is composed from the named settings alone: `questions`,
  `messages`, `eagerness`, `updates_interval_ms` (250 by default, the most
  often there is), `reset_each_turn` and `interruption_ms`. Pipecat's `extra`
  is refused rather than ignored.
- Questions and `messages` (the conversation the questions are read against,
  its last six turns at most) change on the open session through an
  `STTUpdateSettingsFrame`, so the turn and its audio carry on. At most one
  change a second goes out; changes made inside that second go together.
  A session with no questions asks for no decisions.
- `DecisionGate`: readings to commitments, a probability bar plus a dwell,
  per question. `DecisionReadingFrame` and `DecisionCommitFrame` are the two
  frames it works with.
- `EarlyContext`: runs the tool a commitment names while the caller is still
  speaking, and rewrites the LLM service's instruction with the result before
  the turn ends.
- Barge-in: the bot's own speech is reported to the API as playback, and an
  interrupted turn's pending work is dropped.
- A session the API ends is handled by the reason it gives. One that ran out
  of time or heard nothing for too long is replaced at once. One ended by a
  passing fault is reopened after a backoff, as a dropped connection is. Any
  other reason, such as a spent quota or a refused key, is reported as a
  permanent failure at once, so a `ServiceSwitcher` can move off it.
- A feature that is not working says so: a failed transcription or a session
  that finished failed becomes an error frame naming the feature, once per
  feature rather than once per event.
- A pipeline that ends asks the API for the session's receipt and reads it
  before closing. A session that completed with decision readings lost in it
  becomes an error frame saying so.
- STT usage metrics are reported per turn.
