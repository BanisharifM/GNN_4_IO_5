"""The inference feature vector must match the GAT training transform."""

import torch

from src.inference.job_processor import JobProcessor
from src.models.gat import IOPerformanceGAT


def test_inference_augmentation_matches_model() -> None:
    features = torch.arange(90, dtype=torch.float64).reshape(2, 45) / 10
    model = IOPerformanceGAT.__new__(IOPerformanceGAT)
    model.feature_augmentation = True
    processor = JobProcessor.__new__(JobProcessor)

    torch.testing.assert_close(
        processor.augment_features(features), model.augment_features(features)
    )
