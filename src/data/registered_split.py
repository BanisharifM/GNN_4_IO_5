"""Load a frozen feature-group split and verify its corpus provenance."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_registered_split(
    split_path: Path,
    summary_path: Path,
    corpus_path: Path,
    features: np.ndarray,
    target: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Return masks only when split IDs, groups, data and hashes agree."""
    summary = json.loads(summary_path.read_text())
    if sha256(split_path) != summary["split_sha256"]:
        raise ValueError("registered split hash differs from its summary")
    if sha256(corpus_path) != summary["corpus_sha256"]:
        raise ValueError("registered corpus hash differs from its summary")
    with np.load(corpus_path, allow_pickle=False) as corpus:
        source_features = corpus["features"]
        source_target = corpus["target"].reshape(-1)
    if (features.shape != source_features.shape or target.shape != source_target.shape
            or not np.array_equal(features, source_features)
            or not np.array_equal(target, source_target)):
        raise ValueError("loaded model data differs from the registered corpus")
    rows = len(source_target)
    if rows != summary["rows"] or source_features.shape[1] != summary["features"]:
        raise ValueError("registered corpus shape differs from its summary")
    with np.load(split_path, allow_pickle=False) as stored:
        if set(stored.files) != {"train", "val", "test"}:
            raise ValueError("registered split requires train, val and test ID arrays")
        ids = {name: stored[name] for name in ("train", "val", "test")}
    all_ids = []
    for name, part in ids.items():
        if (part.ndim != 1 or not np.issubdtype(part.dtype, np.integer)
                or len(part) == 0 or part[0] < 0 or part[-1] >= rows
                or np.any(part[1:] <= part[:-1])
                or len(part) != summary["splits"][name]["jobs"]):
            raise ValueError(f"invalid registered {name} IDs")
        all_ids.append(part)
    if not np.array_equal(np.sort(np.concatenate(all_ids)), np.arange(rows)):
        raise ValueError("registered split does not partition every corpus row")
    _, groups = np.unique(source_features, axis=0, return_inverse=True)
    group_sets = [np.unique(groups[part]) for part in all_ids]
    for left in range(3):
        for right in range(left + 1, 3):
            if np.intersect1d(group_sets[left], group_sets[right]).size:
                raise ValueError("exact-feature group crosses registered partitions")
    if sum(len(group) for group in group_sets) != summary["exact_feature_groups"]:
        raise ValueError("registered feature group count differs from summary")
    masks = {}
    for name, part in ids.items():
        mask = torch.zeros(rows, dtype=torch.bool)
        mask[part] = True
        masks[f"{name}_mask"] = mask
    return masks
