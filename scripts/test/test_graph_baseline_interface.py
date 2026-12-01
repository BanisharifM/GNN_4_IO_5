"""Graph controls must satisfy the production node-regression contract."""

import math

import pytest
import torch
from torch_geometric.data import Data

from src.models.baselines import create_baseline_model
from src.training.trainer import IOPerformanceTrainer


@pytest.mark.parametrize("arch", ["sage", "gin", "gine", "gt", "gat", "gcn"])
def test_graph_baseline_trains_on_seed_nodes(arch: str, tmp_path) -> None:
    torch.manual_seed(42)
    model = create_baseline_model(
        num_features=2,
        arch=arch,
        hidden_channels=4,
        num_layers=2,
        heads=(2, 1),
        dropout=0,
        dtype=torch.float32,
    )
    batch = Data(
        x=torch.tensor([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0]]),
        y=torch.tensor([[1.0], [2.0], [1000.0]]),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        edge_attr=torch.tensor([[0.4], [0.7], [0.9]]),
        batch_size=2,
    )
    prediction = model(batch.x, batch.edge_index, batch.edge_attr)
    assert prediction.shape == batch.y.shape
    assert torch.isfinite(prediction).all()

    trainer = IOPerformanceTrainer(
        model=model,
        device=torch.device("cpu"),
        learning_rate=0.01,
        optimizer_type="adam",
        scheduler_type="none",
        gradient_clip=0,
        accumulation_steps=1,
        dtype=torch.float32,
        save_dir=tmp_path,
    )
    training = trainer.train_epoch_mini_batch([batch])
    evaluation = trainer.evaluate([batch])
    assert all(math.isfinite(value) for value in training.values())
    assert all(math.isfinite(value) for value in evaluation.values())


def test_graph_baseline_honors_float64() -> None:
    model = create_baseline_model(
        num_features=2,
        arch="sage",
        hidden_channels=4,
        num_layers=2,
        heads=(2, 1),
        dropout=0,
        dtype=torch.float64,
    )
    features = torch.ones((3, 2), dtype=torch.float64)
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    weights = torch.ones((3, 1), dtype=torch.float64)

    prediction = model(features, edges, weights)

    assert prediction.shape == (3, 1)
    assert prediction.dtype == torch.float64
