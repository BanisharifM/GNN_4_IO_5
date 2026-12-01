"""A relabeled subgraph can place the explained node away from row zero."""

import pytest
import torch
from matplotlib import pyplot as plt

from src.interpretability.gnn_explainer import IOGNNExplainer


def test_bottleneck_pattern_uses_target_subgraph_row() -> None:
    explainer = IOGNNExplainer.__new__(IOGNNExplainer)
    explainer.feature_mask_threshold = 0.1
    explainer.explain_node = lambda data, node_idx: {
        "node_mask": torch.tensor([[0.9, 0.0], [0.0, 0.9]]),
        "target_subgraph_idx": 1,
    }

    result = explainer.explain_bottleneck_pattern(None, 3, ["wrong", "target"])

    assert list(result) == ["target"]
    assert result["target"] == pytest.approx(0.9)


def test_figure_uses_mapped_target_and_saves(tmp_path, monkeypatch) -> None:
    explainer = IOGNNExplainer.__new__(IOGNNExplainer)
    explainer.explain_node = lambda data, node_idx: {
        "node_mask": torch.tensor([[0.9, 0.0], [0.0, 0.9]]),
        "target_subgraph_idx": 1,
        "edge_index": torch.tensor([[0], [1]]),
        "edge_mask": torch.tensor([0.8]),
        "subset": torch.tensor([0, 3]),
    }
    monkeypatch.setattr(plt, "show", lambda: None)
    output = tmp_path / "mapped_target.png"

    explainer.visualize_explanation(None, 3, ["wrong", "target"], str(output))

    assert output.is_file()
    assert output.stat().st_size > 0
