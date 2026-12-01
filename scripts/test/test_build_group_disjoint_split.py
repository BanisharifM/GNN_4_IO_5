"""Regression checks for exact-feature group separation."""

import numpy as np
import pytest

from real_applications.scripts.build_group_disjoint_split import make_split


def test_repeated_feature_rows_stay_in_one_partition() -> None:
    features = np.repeat(np.arange(40, dtype=np.float32)[:, None], 3, axis=0)
    target = np.arange(len(features), dtype=np.float32) / 10
    splits, summary = make_split(features, target)
    repeat, repeated_summary = make_split(features, target)
    assert summary == repeated_summary
    assert summary["exact_feature_groups"] == 40
    assert np.array_equal(np.sort(np.concatenate(list(splits.values()))),
                          np.arange(len(features)))
    for name, ids in splits.items():
        assert np.array_equal(ids, repeat[name])
        for feature_id in np.unique(features[ids, 0]):
            assert np.count_nonzero(features[ids, 0] == feature_id) == 3


def test_nonfinite_input_is_rejected() -> None:
    features = np.arange(20, dtype=np.float32)[:, None]
    features[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        make_split(features, np.arange(20, dtype=np.float32))
