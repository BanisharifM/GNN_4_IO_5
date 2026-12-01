"""Mini-batch objectives must ignore labels of sampled context nodes."""

import math

import torch
from torch import nn
from torch_geometric.data import Data

from src.training.trainer import IOPerformanceTrainer


class NodeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.3))

    def forward(self, x, edge_index, edge_attr, batch=None):
        if batch is not None:
            raise ValueError("node training must not use graph pooling")
        return x * self.weight


def make_trainer() -> IOPerformanceTrainer:
    trainer = IOPerformanceTrainer.__new__(IOPerformanceTrainer)
    trainer.model = NodeModel()
    trainer.device = torch.device("cpu")
    trainer.mixed_precision = False
    trainer.accumulation_steps = 1
    trainer.gradient_clip = None
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
    return trainer


def make_batch(context_target: float) -> Data:
    x = torch.arange(1.0, 7.0).reshape(6, 1)
    y = torch.tensor([[1.0], [2.0], *([[context_target]] * 4)])
    return Data(x=x, y=y, edge_index=torch.empty((2, 0), dtype=torch.long),
                edge_attr=torch.empty((0, 1)), batch_size=2)


def test_context_labels_do_not_change_seed_training_or_evaluation() -> None:
    first = make_trainer()
    second = make_trainer()
    normal = make_batch(3.0)
    changed = make_batch(1_000_000.0)
    before = math.sqrt(((0.3 - 1.0) ** 2 + (0.6 - 2.0) ** 2) / 2)

    train_first = first.train_epoch_mini_batch([normal])
    train_second = second.train_epoch_mini_batch([changed])
    assert math.isclose(train_first["loss"], before, rel_tol=1e-6)
    assert train_first == train_second
    assert torch.equal(first.model.weight, second.model.weight)

    eval_first = first.evaluate([normal])
    eval_second = second.evaluate([changed])
    assert eval_first == eval_second
    assert all(math.isfinite(value) for value in eval_first.values())
