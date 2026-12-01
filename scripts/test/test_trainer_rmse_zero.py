"""Keep the training RMSE gradient finite at an exact fit."""

import math

import torch

from src.training.trainer import IOPerformanceTrainer


def test_rmse_loss_has_zero_gradient_at_exact_fit() -> None:
    prediction = torch.zeros(2, requires_grad=True)
    target = torch.zeros(2)

    loss = IOPerformanceTrainer.calculate_rmse_loss(None, prediction, target)
    loss.backward()

    assert loss.item() == 0.0
    assert torch.isfinite(prediction.grad).all()
    assert torch.equal(prediction.grad, torch.zeros_like(prediction))


def test_rmse_loss_matches_definition_away_from_zero() -> None:
    prediction = torch.tensor([3.0, 4.0], requires_grad=True)
    target = torch.zeros(2)

    loss = IOPerformanceTrainer.calculate_rmse_loss(None, prediction, target)

    assert math.isclose(loss.item(), math.sqrt(12.5), rel_tol=1e-7)
