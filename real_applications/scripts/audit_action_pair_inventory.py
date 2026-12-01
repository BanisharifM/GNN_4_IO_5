"""Check stored paired outcomes before training an intervention model."""

import argparse
import json
import logging
import math
import statistics
from collections import defaultdict
from pathlib import Path

LOGGER = logging.getLogger(__name__)


def checked_interval(ratios: list[float], median: float, interval: list[float]) -> None:
    if len(ratios) != 11 or len(interval) != 2:
        raise ValueError("expected 11 paired ratios and a two-sided interval")
    if any(not math.isfinite(value) or value <= 0 for value in ratios + [median] + interval):
        raise ValueError("nonpositive or nonfinite timing value")
    ordered = sorted(ratios)
    expected = (ordered[2], statistics.median(ordered), ordered[8])
    observed = (interval[0], median, interval[1])
    if any(not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
           for a, b in zip(expected, observed)):
        raise ValueError(f"paired summary differs from saved ratios: {observed} vs {expected}")


def read_effect(case: dict, source: Path) -> tuple[int, float, list[float]]:
    data = json.loads(source.read_text())
    if case["format"] == "audit":
        if data.get("violations") != []:
            raise ValueError(f"audit violations: {data.get('violations')}")
        result = data["verdicts"][case["pair_key"]]
        count = result["n_pairs"]
        ratios = result["pair_ratios"]
        median = result["speedup"]
        interval = result["speedup_ci"]
    elif case["format"] == "wacomm":
        if data.get("scientific_history_equal") is not True:
            raise ValueError("WaComM++ scientific history differs")
        ratios = [pair["ratio"] for pair in data["pairs"]]
        count = len(ratios)
        median = data["median_ratio"]
        interval = data["median_ratio_93_46_interval"]
    elif case["format"] == "casino":
        ratios = [pair["wall_ratio"] for pair in data["rows"]]
        count = len(ratios)
        median = data["paired_median_wall_ratio"]
        interval = data["paired_median_93_46_interval"]
        for repeat in range(1, count + 1):
            check = json.loads((source.parent / f"repeat_{repeat}" / "pair_check.json").read_text())
            if check.get("science_pass") is not True:
                raise ValueError(f"CASINO repeat {repeat} failed science check")
    else:
        raise ValueError(f"unknown source format: {case['format']}")
    if count != 11:
        raise ValueError(f"expected 11 pairs, found {count}")
    checked_interval(ratios, median, interval)
    return count, median, interval


def classify(interval: list[float], threshold: float = 1.10) -> str:
    if interval[0] > threshold:
        return "useful"
    if interval[1] < threshold:
        return "below_threshold"
    return "unknown"


def evaluate(manifest: dict, roots: dict[str, Path]) -> dict:
    rows = []
    for case in manifest["cases"]:
        source = roots[case["root"]] / case["source"]
        count, median, interval = read_effect(case, source)
        profile = None
        if case.get("baseline_features"):
            feature_root = roots[case["baseline_features_root"]]
            profile = feature_root / case["baseline_features"]
            features = json.loads(profile.read_text())
            if len(features["feature_names"]) != 45 or len(features["features_raw"]) != 45:
                raise ValueError(f"invalid production baseline vector: {profile}")
        relation = case["baseline_profile_relation"]
        if (profile is None) != (relation == "none"):
            raise ValueError(f"profile relation conflicts with file: {case['id']}")
        if relation not in ("none", "paired_first_baseline", "same_config_earlier_run"):
            raise ValueError(f"unknown profile relation: {relation}")
        rows.append({
            "id": case["id"], "family": case["family"],
            "full_application": case["full_application"],
            "action_type": case["action_type"], "action": case["action"],
            "storage_tier": case["storage_tier"], "profiler": case["profiler"],
            "prior_outcome_exposed": case["prior_outcome_exposed"],
            "baseline_profile_verified": profile is not None,
            "baseline_profile_relation": relation,
            "target_in_production_features": case["target_in_production_features"],
            "science_pass": True, "pairs": count, "median_ratio": median,
            "ratio_interval": interval, "effect": classify(interval),
            "source": str(source), "baseline_features": str(profile) if profile else None,
        })
    eligible = [row for row in rows if row["full_application"]
                and row["baseline_profile_verified"]]
    families = sorted({row["family"] for row in eligible})
    action_families: dict[str, set[str]] = defaultdict(set)
    for row in eligible:
        action_families[row["action_type"]].add(row["family"])
    shared = {action: sorted(group) for action, group in action_families.items()
              if len(group) >= 2}
    negatives = [row["id"] for row in eligible if row["effect"] == "below_threshold"]
    gates = {"three_families": len(families) >= 3,
             "shared_action_type": bool(shared),
             "confirmed_below_threshold": bool(negatives)}
    return {"rows": rows, "eligible_families": families,
            "shared_action_types": shared, "confirmed_below_threshold": negatives,
            "gates": gates, "action_model_allowed": all(gates.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--iosage-root", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    roots = {"repo": args.repo_root, "iosage": args.iosage_root,
             "scratch": args.scratch_root}
    report = evaluate(json.loads(args.manifest.read_text()), roots)
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    LOGGER.info("checked %d series from %d eligible families; action model allowed: %s",
                len(report["rows"]), len(report["eligible_families"]),
                report["action_model_allowed"])


if __name__ == "__main__":
    main()
