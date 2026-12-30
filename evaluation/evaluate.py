"""Score review responses against a deterministic, phrase-based coverage rubric."""

import argparse
import hashlib
import json
from pathlib import Path


FIXTURE_PATH = Path(__file__).with_name("cases.json")


def _validate_fixtures(fixtures):
    scenario_ids = set()
    for scenario in fixtures.get("scenarios", []):
        scenario_id = scenario.get("id")
        if not scenario_id or scenario_id in scenario_ids:
            raise ValueError("Scenario IDs must be present and unique.")
        scenario_ids.add(scenario_id)
        criterion_ids = set()
        for criterion in scenario.get("criteria", []):
            criterion_id = criterion.get("id")
            if not criterion_id or criterion_id in criterion_ids:
                raise ValueError("Criterion IDs must be present and unique per scenario.")
            if not criterion.get("matches_any"):
                raise ValueError("Each criterion must define at least one match phrase.")
            criterion_ids.add(criterion_id)
    if not scenario_ids:
        raise ValueError("At least one scenario is required.")


def score_response(text, criteria):
    """Return exact phrase-coverage details for one response."""
    normalized_text = text.casefold()
    covered = []
    missing = []
    details = []
    for criterion in criteria:
        matched = [
            phrase for phrase in criterion["matches_any"]
            if phrase.casefold() in normalized_text
        ]
        detail = {
            "id": criterion["id"],
            "label": criterion["label"],
            "matched_phrases": matched,
        }
        details.append(detail)
        if matched:
            covered.append(criterion["id"])
        else:
            missing.append(criterion["id"])
    total = len(criteria)
    return {
        "covered_count": len(covered),
        "criterion_count": total,
        "coverage_percent": round(100 * len(covered) / total, 2) if total else 0.0,
        "covered": covered,
        "missing": missing,
        "criteria": details,
    }


def evaluate(fixtures, responses=None, fixture_bytes=None):
    """Evaluate bundled calibration examples or one or more supplied responses."""
    _validate_fixtures(fixtures)
    response_map = responses or {}
    known_ids = {scenario["id"] for scenario in fixtures["scenarios"]}
    unknown_ids = set(response_map) - known_ids
    if unknown_ids:
        raise ValueError("Responses contain unknown scenario IDs: " + ", ".join(sorted(unknown_ids)))

    evaluated = []
    for scenario in fixtures["scenarios"]:
        if responses is None:
            examples = scenario.get("examples", [])
        else:
            examples = response_map.get(scenario["id"], [])
        if not examples:
            continue
        for example in examples:
            text = example.get("text")
            if not isinstance(text, str):
                raise ValueError("Each response must have a text string.")
            evaluated.append({
                "scenario_id": scenario["id"],
                "response_id": example.get("id", "response"),
                **score_response(text, scenario["criteria"]),
            })

    if not evaluated:
        raise ValueError("No responses were provided for evaluation.")
    total_criteria = sum(item["criterion_count"] for item in evaluated)
    covered_criteria = sum(item["covered_count"] for item in evaluated)
    perfect_responses = sum(item["coverage_percent"] == 100 for item in evaluated)
    fixture_bytes = fixture_bytes or json.dumps(
        fixtures, ensure_ascii=False, sort_keys=True,
    ).encode("utf-8")
    return {
        "evaluation_version": 1,
        "scoring": "case-insensitive literal phrase coverage; not semantic or expert judgment",
        "mode": "calibration_examples" if responses is None else "provided_responses",
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "response_count": len(evaluated),
        "criterion_count": total_criteria,
        "covered_criterion_count": covered_criteria,
        "micro_coverage_percent": round(100 * covered_criteria / total_criteria, 2),
        "perfect_response_count": perfect_responses,
        "perfect_response_rate_percent": round(100 * perfect_responses / len(evaluated), 2),
        "responses": evaluated,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=FIXTURE_PATH)
    parser.add_argument(
        "--responses",
        type=Path,
        help="Optional JSON object mapping scenario IDs to arrays of {id, text} responses.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("results.json"),
    )
    args = parser.parse_args(argv)

    fixture_bytes = args.fixtures.read_bytes()
    fixtures = json.loads(fixture_bytes.decode("utf-8"))
    responses = None
    if args.responses:
        responses = json.loads(args.responses.read_text(encoding="utf-8"))
    result = evaluate(fixtures, responses, fixture_bytes)
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
