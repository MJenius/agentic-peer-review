import json
import unittest
from pathlib import Path

from evaluation.evaluate import evaluate, score_response


FIXTURES_PATH = Path(__file__).parents[1] / "evaluation" / "cases.json"


class ReviewQualityEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_bytes = FIXTURES_PATH.read_bytes()
        cls.fixtures = json.loads(cls.fixture_bytes.decode("utf-8"))

    def test_phrase_coverage_is_case_insensitive_and_reports_missing_criteria(self):
        criteria = [
            {"id": "a", "label": "Criterion A", "matches_any": ["Patient-level split"]},
            {"id": "b", "label": "Criterion B", "matches_any": ["confidence intervals"]},
        ]
        score = score_response("Use a PATIENT-LEVEL SPLIT.", criteria)
        self.assertEqual(score["covered"], ["a"])
        self.assertEqual(score["missing"], ["b"])
        self.assertEqual(score["coverage_percent"], 50)

    def test_fixture_calibration_examples_separate_actionable_and_shallow_reviews(self):
        result = evaluate(self.fixtures, fixture_bytes=self.fixture_bytes)
        scores = {
            (item["scenario_id"], item["response_id"]): item["coverage_percent"]
            for item in result["responses"]
        }
        for scenario in self.fixtures["scenarios"]:
            strong = next(
                example for example in scenario["examples"]
                if example["id"] not in {"shallow-review", "unsupported-verdict", "generic-feasibility"}
            )
            weak = next(
                example for example in scenario["examples"]
                if example["id"] in {"shallow-review", "unsupported-verdict", "generic-feasibility"}
            )
            self.assertEqual(scores[(scenario["id"], strong["id"])], 100)
            self.assertLess(scores[(scenario["id"], weak["id"])], 100)
        self.assertEqual(result["mode"], "calibration_examples")
        self.assertEqual(result["response_count"], 6)
        self.assertEqual(result["micro_coverage_percent"], 50)
        self.assertEqual(result["perfect_response_rate_percent"], 50)

    def test_custom_responses_are_scored_without_changing_fixtures(self):
        responses = {
            "clinical-validation": [
                {"id": "candidate", "text": "Use a patient-level split and confidence intervals."},
            ],
        }
        result = evaluate(self.fixtures, responses, self.fixture_bytes)
        self.assertEqual(result["mode"], "provided_responses")
        self.assertEqual(result["response_count"], 1)
        self.assertEqual(result["criterion_count"], 4)
        self.assertEqual(result["covered_criterion_count"], 2)

    def test_evaluation_is_reproducible_for_identical_inputs(self):
        first = evaluate(self.fixtures, fixture_bytes=self.fixture_bytes)
        second = evaluate(self.fixtures, fixture_bytes=self.fixture_bytes)
        self.assertEqual(first, second)
        self.assertEqual(len(first["fixture_sha256"]), 64)

    def test_unknown_scenario_and_empty_evaluation_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown scenario"):
            evaluate(self.fixtures, {"not-a-scenario": [{"text": "response"}]})
        with self.assertRaisesRegex(ValueError, "No responses"):
            evaluate(self.fixtures, {})


if __name__ == "__main__":
    unittest.main()
