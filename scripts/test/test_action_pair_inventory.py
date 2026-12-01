"""Checks for the paired action data gate."""

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE = (Path(__file__).resolve().parents[2] / "real_applications" / "scripts"
          / "audit_action_pair_inventory.py")
SPEC = importlib.util.spec_from_file_location("audit_action_pair_inventory", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ActionPairInventoryTest(unittest.TestCase):
    def test_interval_matches_raw_pairs(self):
        MODULE.checked_interval(list(range(1, 12)), 6, [3, 9])
        with self.assertRaisesRegex(ValueError, "differs"):
            MODULE.checked_interval(list(range(1, 12)), 7, [3, 9])

    def test_inconclusive_is_not_negative(self):
        self.assertEqual(MODULE.classify([0.98, 1.12]), "unknown")
        self.assertEqual(MODULE.classify([0.91, 1.05]), "below_threshold")

    def test_distinct_families_do_not_imply_shared_action(self):
        cases = [{"id": str(index), "family": family, "full_application": True,
                  "action_type": f"action_{index}", "action": "registered change",
                  "root": "repo", "source": f"{index}.json", "format": "audit",
                  "storage_tier": "/work/hdd", "profiler": "Darshan",
                  "prior_outcome_exposed": True,
                  "baseline_features_root": "repo", "baseline_features": "features.json",
                  "baseline_profile_relation": "paired_first_baseline",
                  "target_in_production_features": False}
                 for index, family in enumerate(("WRF", "CASINO", "WaComM++"))]
        features = {"feature_names": list(range(45)),
                    "features_raw": {str(index): 1 for index in range(45)}}
        with (
            patch.object(MODULE, "read_effect", return_value=(11, 1.0, [0.9, 1.05])),
            patch.object(Path, "read_text", return_value=json.dumps(features)),
        ):
            report = MODULE.evaluate({"cases": cases}, {"repo": Path("/unused")})
        self.assertEqual(len(report["eligible_families"]), 3)
        self.assertTrue(report["gates"]["three_families"])
        self.assertFalse(report["gates"]["shared_action_type"])
        self.assertFalse(report["action_model_allowed"])


if __name__ == "__main__":
    unittest.main()
