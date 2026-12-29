"""What the service asks the API for."""

import unittest

from pipecat_accelvoice.stt import session_config


class SessionTest(unittest.TestCase):
    def test_a_transcription_session_with_decisions_and_semantic_turns(self):
        questions = [{"id": "q", "question": "?", "options": [{"id": "y", "text": "yes"}]}]
        session = session_config(questions, rate=16000, eagerness="high", interval_ms=250)
        self.assertEqual(session["audio"]["input"]["transcription"], {"interim_results": True})
        self.assertEqual(session["audio"]["input"]["format"], {"type": "audio/pcm", "rate": 16000})
        self.assertEqual(session["audio"]["input"]["turn_detection"], {"type": "semantic_vad", "eagerness": "high"})
        self.assertEqual(session["decisions"], {"questions": questions, "interval_ms": 250, "reset_each_turn": True})

    def test_eagerness_is_the_api_s_unless_one_is_given(self):
        """A default written here would be a second copy of the API's own."""
        questions = [{"id": "q", "question": "?", "options": [{"id": "y", "text": "yes"}, {"id": "n", "text": "no"}]}]
        session = session_config(questions, rate=16000, eagerness=None, interval_ms=250)
        self.assertEqual(session["audio"]["input"]["turn_detection"], {"type": "semantic_vad"})

    def test_readings_can_be_left_to_look_back_across_turns(self):
        questions = [{"id": "q", "question": "?", "options": [{"id": "y", "text": "yes"}, {"id": "n", "text": "no"}]}]
        session = session_config(questions, rate=16000, eagerness=None, interval_ms=250, reset_each_turn=False)
        self.assertIs(session["decisions"]["reset_each_turn"], False)

    def test_the_decision_window_is_the_api_s_unless_one_is_given(self):
        questions = [{"id": "q", "question": "?", "options": [{"id": "y", "text": "yes"}, {"id": "n", "text": "no"}]}]
        self.assertNotIn("window_ms", session_config(questions, rate=16000, eagerness=None, interval_ms=250)["decisions"])
        session = session_config(questions, rate=16000, eagerness=None, interval_ms=250, window_ms=10000)
        self.assertEqual(session["decisions"]["window_ms"], 10000)

    def test_which_audio_decisions_read_is_the_api_s_unless_one_is_given(self):
        questions = [{"id": "q", "question": "?", "options": [{"id": "y", "text": "yes"}, {"id": "n", "text": "no"}]}]
        self.assertNotIn("audio", session_config(questions, rate=16000, eagerness=None, interval_ms=250)["decisions"])
        session = session_config(questions, rate=16000, eagerness=None, interval_ms=250, decision_audio="all")
        self.assertEqual(session["decisions"]["audio"], "all")

    def test_a_language_is_named_only_when_one_is_set(self):
        questions = [{"id": "q", "question": "?", "options": [{"id": "y", "text": "yes"}, {"id": "n", "text": "no"}]}]
        plain = session_config(questions, rate=16000, eagerness=None, interval_ms=250)
        self.assertEqual(plain["audio"]["input"]["transcription"], {"interim_results": True})
        french = session_config(questions, rate=16000, eagerness=None, interval_ms=250, language="fr")
        self.assertEqual(french["audio"]["input"]["transcription"], {"language": "fr", "interim_results": True})


if __name__ == "__main__":
    unittest.main()
