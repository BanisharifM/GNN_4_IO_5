"""Checks for frozen split provenance and group boundaries."""

import json

import numpy as np
import pytest

from real_applications.scripts.build_group_disjoint_split import make_split
from src.data.registered_split import load_registered_split, sha256


def save_fixture(tmp_path):
    features = np.repeat(np.arange(40, dtype=np.float32)[:, None], 3, axis=0)
    target = np.arange(len(features), dtype=np.float32)
    corpus_path = tmp_path / "corpus.npz"
    split_path = tmp_path / "splits.npz"
    summary_path = tmp_path / "summary.json"
    np.savez_compressed(corpus_path, features=features, target=target)
    splits, summary = make_split(features, target)
    np.savez_compressed(split_path, **splits)
    summary["corpus_sha256"] = sha256(corpus_path)
    summary["split_sha256"] = sha256(split_path)
    summary_path.write_text(json.dumps(summary))
    return features, target, splits, corpus_path, split_path, summary_path


def test_registered_split_maps_exact_ids(tmp_path):
    features, target, ids, corpus, split, summary = save_fixture(tmp_path)
    masks = load_registered_split(split, summary, corpus, features, target)
    for name, expected in ids.items():
        assert np.array_equal(np.flatnonzero(masks[f"{name}_mask"].numpy()), expected)


def test_registered_split_rejects_hash_and_data_mismatch(tmp_path):
    features, target, _, corpus, split, summary = save_fixture(tmp_path)
    modified = features.copy()
    modified[0, 0] += 1
    with pytest.raises(ValueError, match="loaded model data"):
        load_registered_split(split, summary, corpus, modified, target)
    record = json.loads(summary.read_text())
    record["split_sha256"] = "0" * 64
    summary.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="split hash"):
        load_registered_split(split, summary, corpus, features, target)


def test_registered_split_rejects_cross_partition_group(tmp_path):
    features, target, ids, corpus, split, summary = save_fixture(tmp_path)
    train_group = features[ids["train"][0], 0]
    val_group = features[ids["val"][0], 0]
    train_row = ids["train"][features[ids["train"], 0] == train_group][0]
    val_row = ids["val"][features[ids["val"], 0] == val_group][0]
    ids["train"][ids["train"] == train_row] = val_row
    ids["val"][ids["val"] == val_row] = train_row
    ids = {name: np.sort(part) for name, part in ids.items()}
    np.savez_compressed(split, **ids)
    record = json.loads(summary.read_text())
    record["split_sha256"] = sha256(split)
    summary.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="feature group crosses"):
        load_registered_split(split, summary, corpus, features, target)
