"""Check inverse scaling of the Darshan log10 throughput target."""

import math

import pytest
import torch

from src.training.metrics import PerformanceMetrics


def test_denormalized_rmse_uses_log10_inverse() -> None:
    predictions = torch.tensor([math.log10(11), math.log10(101)])
    targets = torch.tensor([math.log10(11), 0.0])

    result = PerformanceMetrics(denormalize=True).calculate_metrics(
        predictions, targets
    )

    assert result["rmse"] == pytest.approx(100 / math.sqrt(2), rel=1e-6)
    assert result["rmse_log"] == pytest.approx(math.log10(101) / math.sqrt(2), rel=1e-6)
