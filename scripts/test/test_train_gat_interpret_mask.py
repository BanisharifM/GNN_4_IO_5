"""Interpret only low-bandwidth jobs that belong to the test split."""

import pytest
import torch

from scripts.train_gat import poor_test_nodes


def test_low_bandwidth_training_node_is_not_selected() -> None:
    labels = torch.tensor([[0.1], [1.0], [1.1], [1.2]])
    test_mask = torch.tensor([False, True, False, True])

    selected = poor_test_nodes(labels, test_mask)

    assert selected.ndim == 1
    assert selected.tolist() == []


def test_low_bandwidth_test_nodes_are_selected_once() -> None:
    labels = torch.tensor([[0.1], [0.2], [0.3], [1.1], [1.2]])
    test_mask = torch.tensor([False, True, False, False, True])

    assert poor_test_nodes(labels, test_mask).tolist() == [1]


def test_test_mask_length_must_match_targets() -> None:
    with pytest.raises(ValueError, match="test mask and target lengths differ"):
        poor_test_nodes(torch.zeros(3, 1), torch.zeros(2, dtype=torch.bool))
