"""Check the GAT layer's optional attention output contract."""

import torch

from src.models.gat import EnhancedGATConv


def test_attention_is_returned_only_when_requested() -> None:
    torch.manual_seed(42)
    layer = EnhancedGATConv(2, 2, heads=1, dropout=0, dtype=torch.float32)
    layer.eval()
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    edges = torch.tensor([[0, 1], [1, 0]])
    weights = torch.ones(2, 1)

    with torch.no_grad():
        prediction_with_attention, attention = layer(
            features, edges, weights, return_attention_weights=True
        )
        prediction_without_attention, absent_attention = layer(
            features, edges, weights, return_attention_weights=False
        )

    assert attention is not None
    assert absent_attention is None
    assert layer.attention_weights is None
    torch.testing.assert_close(prediction_with_attention, prediction_without_attention)
