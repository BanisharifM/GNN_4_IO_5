"""Freeze a Cori split with exact feature rows confined to one partition."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

LOGGER = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_split(features: np.ndarray, target: np.ndarray,
               seed: int = 42) -> tuple[dict[str, np.ndarray], dict]:
    if features.ndim != 2 or target.shape != (len(features),):
        raise ValueError("feature and target shapes differ")
    if len(features) < 5 or not np.isfinite(features).all() or not np.isfinite(target).all():
        raise ValueError("too few rows or nonfinite input")

    _, group_ids = np.unique(features, axis=0, return_inverse=True)
    dummy = np.zeros(len(features), dtype=np.uint8)
    first = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    remain, test = next(first.split(dummy, groups=group_ids))
    second = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1)
    train_relative, val_relative = next(
        second.split(dummy[remain], groups=group_ids[remain]))
    splits = {
        "train": np.sort(remain[train_relative]),
        "val": np.sort(remain[val_relative]),
        "test": np.sort(test),
    }
    all_ids = np.concatenate(list(splits.values()))
    if not np.array_equal(np.sort(all_ids), np.arange(len(features))):
        raise ValueError("split does not partition every row exactly once")
    group_sets = [np.unique(group_ids[ids]) for ids in splits.values()]
    for left in range(3):
        for right in range(left + 1, 3):
            if np.intersect1d(group_sets[left], group_sets[right]).size:
                raise ValueError("feature group crosses partitions")

    summary = {
        "seed": seed,
        "rows": len(features),
        "features": features.shape[1],
        "exact_feature_groups": int(group_ids.max()) + 1,
        "splits": {
            name: {
                "jobs": len(ids),
                "groups": len(group_sets[position]),
                "target_quartiles": np.quantile(target[ids], [0, 0.25, 0.5, 0.75, 1]).tolist(),
            }
            for position, (name, ids) in enumerate(splits.items())
        },
    }
    return splits, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-npz", type=Path, required=True)
    parser.add_argument("--split-npz", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.split_npz.exists() or args.summary_json.exists():
        parser.error("output already exists")
    with np.load(args.corpus_npz) as stored:
        features = stored["features"]
        target = stored["target"]
    if features.shape != (1_000_000, 45):
        raise ValueError(f"unexpected registered corpus shape: {features.shape}")
    splits, summary = make_split(features, target)
    summary["corpus_sha256"] = sha256(args.corpus_npz)
    summary["script_sha256"] = sha256(Path(__file__))
    args.split_npz.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.split_npz, **splits)
    summary["split_sha256"] = sha256(args.split_npz)
    args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    LOGGER.info("saved split to %s and summary to %s", args.split_npz, args.summary_json)


if __name__ == "__main__":
    main()
