"""The gate, with nothing around it: bar, dwell, flips and the reset."""

import unittest

from pipecat_accelvoice import Gates, Question

QUESTION = Question(
    id="reason",
    question="What is the caller calling about?",
    options=[{"id": "a", "text": "A"}, {"id": "b", "text": "B"}],
    call=lambda option: ("lookup", {"which": option}) if option == "a" else None,
)


def reading(a: float, b: float) -> list[dict]:
    return [{"id": "reason", "options": [{"id": "a", "text": "A", "probability": a}, {"id": "b", "text": "B", "probability": b}]}]


class GateTest(unittest.TestCase):
    def test_commits_once_the_leader_has_held_for_the_dwell(self):
        gates = Gates([QUESTION], bar=0.6, dwell_ms=250)
        self.assertEqual(gates.read(reading(0.7, 0.3), 0), [])
        self.assertEqual(gates.read(reading(0.7, 0.3), 160), [])
        commits = gates.read(reading(0.8, 0.2), 320)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[0].option, "a")
        self.assertEqual(commits[0].audio_ms, 320)
        self.assertEqual(commits[0].call, ("lookup", {"which": "a"}))
        self.assertFalse(commits[0].flip)

    def test_a_dip_below_the_bar_restarts_the_dwell(self):
        gates = Gates([QUESTION], bar=0.6, dwell_ms=250)
        gates.read(reading(0.7, 0.3), 0)
        gates.read(reading(0.5, 0.5), 160)
        self.assertEqual(gates.read(reading(0.7, 0.3), 320), [])
        self.assertEqual(len(gates.read(reading(0.7, 0.3), 640)), 1)

    def test_the_same_commitment_is_not_repeated(self):
        gates = Gates([QUESTION], bar=0.6, dwell_ms=0)
        self.assertEqual(len(gates.read(reading(0.9, 0.1), 0)), 1)
        self.assertEqual(gates.read(reading(0.9, 0.1), 80), [])

    def test_a_change_of_mind_is_a_flip_that_calls_nothing_when_the_answer_does_not(self):
        gates = Gates([QUESTION], bar=0.6, dwell_ms=0)
        gates.read(reading(0.9, 0.1), 0)
        commits = gates.read(reading(0.1, 0.9), 80)
        self.assertEqual(commits[0].option, "b")
        self.assertTrue(commits[0].flip)
        self.assertIsNone(commits[0].call)
        self.assertEqual(gates.flips, 1)

    def test_reset_asks_again(self):
        gates = Gates([QUESTION], bar=0.6, dwell_ms=0)
        gates.read(reading(0.9, 0.1), 0)
        gates.reset()
        self.assertEqual(len(gates.read(reading(0.9, 0.1), 80)), 1)

    def test_unknown_questions_are_ignored(self):
        gates = Gates([QUESTION], bar=0.6, dwell_ms=0)
        self.assertEqual(gates.read([{"id": "other", "options": [{"id": "x", "probability": 1.0}]}], 0), [])


if __name__ == "__main__":
    unittest.main()
