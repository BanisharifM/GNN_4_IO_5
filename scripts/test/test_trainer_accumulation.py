"""Ensure a short final gradient window updates the model once."""

import pytest
import torch
from torch import nn
from torch_geometric.data import Data

from src.training.trainer import IOPerformanceTrainer


class ScalarRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[1.0]]))

    def forward(self, features: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        return features @ self.weight


@pytest.mark.parametrize(
    ("accumulation_steps", "expected_steps"), [(1, 3), (2, 2), (4, 1)]
)
def test_final_incomplete_accumulation_window_steps(
    tmp_path, monkeypatch, accumulation_steps: int, expected_steps: int
) -> None:
    model = ScalarRegressor()
    trainer = IOPerformanceTrainer(
        model=model,
        device=torch.device("cpu"),
        learning_rate=0.1,
        weight_decay=0,
        optimizer_type="sgd",
        scheduler_type="none",
        gradient_clip=0,
        accumulation_steps=accumulation_steps,
        dtype=torch.float32,
        save_dir=tmp_path,
    )
    batch = Data(
        x=torch.tensor([[1.0]]),
        y=torch.tensor([[0.0]]),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_attr=torch.empty((0, 1)),
    )
    batch.batch_size = 1
    step_count = 0
    original_step = trainer.optimizer.step

    def counted_step(*args, **kwargs):
        nonlocal step_count
        step_count += 1
        return original_step(*args, **kwargs)

    monkeypatch.setattr(trainer.optimizer, "step", counted_step)

    trainer.train_epoch_mini_batch([batch, batch, batch])

    assert step_count == expected_steps
    assert model.weight.item() < 1.0
    assert model.weight.grad is None
