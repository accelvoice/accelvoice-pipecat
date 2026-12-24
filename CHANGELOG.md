# Changelog

## 1.2.0

Needs `accelvoice` 1.2.

- Questions change on the open session instead of opening a new one, so the
  turn and its audio carry on. At most one change a second goes out; changes
  made inside that second go together.
- `Settings(messages=...)`: the conversation the questions are read against,
  its last six turns at most, replaced whole on each change. Nothing of the
  conversation is sent unless the application sends it.
- `enable_eager_end_of_turn=True` starts the reply when the API judges the
  caller finished, from the transcript so far, and withdraws it if the
  caller goes on. Off by default.
- Interim and final transcript frames carry the language the API transcribed
  in: the one set, or the one it detected.
- Asks the API for interim results by their new name, `interim_results`.
- `updates_interval_ms` defaults to None, which leaves the reporting interval
  to the API: a reading every 250 ms.
- Audio goes at the transport's rate when it is 8, 16 or 24 kHz, and at
  16 kHz otherwise, instead of always at 24 kHz.
- A session with no questions asks for no decisions.
- Interim transcripts now arrive while the caller speaks. The session asks
  for transcript previews, and each `accelvoice.transcript.updated` becomes
  an `InterimTranscriptionFrame` carrying the whole turn so far. Before, the
  interims were built from the transcript's deltas, which the API sends only
  as it closes the turn, so they all arrived at its end. A preview cut
  mid-word ends in a hyphen.

## 1.1.0

Needs `accelvoice` 1.1, which raises the reason the API gave when it ends a
session.

- A session the API ends is handled by the reason it gives. One that ran out
  of time or heard nothing for too long is replaced at once and reported as
  no error, since the call outlives it. One ended by a passing fault (the
  service unavailable, a lapsed lease, a capacity or rate limit) is reopened
  after a backoff, as a dropped connection is. Any other reason — a spent
  quota, a refused key, a suspended account — is reported as a permanent
  failure at once, instead of after several attempts that could not succeed.

## 1.0.0

First published release. Tested with Pipecat 1.17.0 and `accelvoice` 1.0,
on Python 3.11 to 3.13.

- `AccelvoiceSTTService`: Accel1's realtime interface in the STT slot —
  interim and final transcription frames, a decision reading several times a
  second, and turns that close when the caller sounds finished rather than
  when they pause. `end_turn()` closes the open turn by hand.
- `DecisionGate`: readings to commitments, a probability bar plus a dwell,
  per question. `DecisionReadingFrame` and `DecisionCommitFrame` are the two
  frames it works with.
- `EarlyContext`: runs the tool a commitment names while the caller is still
  speaking, and rewrites the LLM service's instruction with the result before
  the turn ends.
- The session is composed from the named settings alone: `questions`,
  `eagerness`, `updates_interval_ms` (-1, each reading as it is made), `reset_each_turn`
  (True, each turn's readings start clean) and `interruption_ms`. Each
  can be changed on a running pipeline with an `STTUpdateSettingsFrame`,
  which opens a new session once the caller stops speaking.
  Pipecat's `extra` is refused rather than ignored.
- Barge-in: the bot's own speech is reported to the API as playback, and an
  interrupted turn's pending work is dropped.
- A session that goes away is reopened once the caller stops speaking; one
  that will not stay up is reported as a permanent failure, so a
  `ServiceSwitcher` can move off it.
- A feature that is not working says so: a failed transcription or a session
  that finished failed becomes an error frame naming the feature, once per feature
  rather than once per event.
- A pipeline that ends asks the API for the session's receipt and reads it
  before closing. A session that completed with decision readings lost in it
  becomes an error frame saying so.
- STT usage metrics are reported per turn.
