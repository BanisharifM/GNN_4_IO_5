"""Target attribution uses neighbors that send messages into the target."""

import pytest
import torch
from matplotlib import pyplot as plt
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

from src.interpretability.attention_analyzer import AttentionAnalyzer


class TinyGAT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = GATConv(2, 1, heads=1, concat=False, edge_dim=1,
                            add_self_loops=False)

    def forward(self, x, edge_index, edge_attr, return_attention=False):
        if return_attention:
            out, weights = self.conv(
                x, edge_index, edge_attr, return_attention_weights=True,
            )
            return out, [weights]
        return self.conv(x, edge_index, edge_attr)


def test_unlabeled_target_uses_incoming_attention_and_edge_weights(tmp_path, monkeypatch) -> None:
    torch.manual_seed(42)
    data = Data(
        x=torch.tensor([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [10.0, 10.0]]),
        edge_index=torch.tensor([[0, 2, 1], [1, 1, 3]]),
        edge_attr=torch.tensor([[0.2], [0.8], [0.4]]),
    )
    analyzer = AttentionAnalyzer(TinyGAT(), ["a", "b"], torch.device("cpu"))

    neighbors = analyzer.identify_influential_neighbors(data, 1, top_k=3)
    scores = analyzer.attention_based_bottleneck_detection(data, 1, threshold=0)

    assert set(neighbors["neighbor_idx"].tolist()) == {0, 2}
    assert dict(zip(neighbors["neighbor_idx"], neighbors["similarity"])) == pytest.approx({
        0: 0.2, 2: 0.8,
    })
    assert scores
    assert set(scores).issubset({"a", "b"})

    patterns = analyzer.analyze_attention_patterns(data, [1])
    assert patterns.loc[0, "num_neighbors"] == 2
    assert patterns.loc[0, "top1_neighbor"] in {0, 2}
    monkeypatch.setattr(plt, "show", lambda: None)
    graph_path = tmp_path / "incoming_graph.png"
    heatmap_path = tmp_path / "incoming_heatmap.png"
    analyzer.visualize_attention_graph(data, 1, save_path=str(graph_path))
    analyzer.attention_heatmap(data, [1], save_path=str(heatmap_path))
    assert graph_path.is_file() and graph_path.stat().st_size > 0
    assert heatmap_path.is_file() and heatmap_path.stat().st_size > 0
