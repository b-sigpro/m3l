# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import torch

import pytest

from m3l.audio.common import preprocessors as legacy
from m3l.audio.common.transforms import Scale
from m3l.common.preprocessors import Scale as CompatibilityScale
from m3l.common.transforms import Concat, Normalize


@pytest.mark.parametrize(
    "factory",
    [
        lambda: legacy.BatchNormalize(8),
        legacy.Clamp,
        legacy.GaussianNoise,
        legacy.Mixup,
        lambda: legacy.Normalize(8),
        legacy.Scale,
        lambda: legacy.SpecAugment(n_time_masks=1, time_mask_param=4, n_freq_masks=1, freq_mask_param=2),
        legacy.TimeRoll,
        legacy.TimeWarp,
        lambda: legacy.Preprocessor(16000, 64, 16, 8),
    ],
)
def test_legacy_constructor_warns(factory):
    with pytest.warns(FutureWarning, match="deprecated"):
        factory()


def test_legacy_normalize_checkpoint():
    with pytest.warns(FutureWarning):
        transform = legacy.Normalize(8)
    state = {"running_mean": torch.zeros(1, 8, 1), "running_power": torch.ones(1, 8, 1)}
    transform.load_state_dict(state, strict=True)
    assert set(transform.state_dict()) == set(state)
    assert Normalize(8).running_mean.shape == (8,)


def test_compatibility_alias():
    assert CompatibilityScale is Scale


def test_concat():
    targets = {"label": torch.tensor([1])}
    features, result = Concat(("a", "b"), "a")({"a": torch.ones(1, 2), "b": torch.zeros(1, 2)}, targets)
    assert set(features) == {"a"}
    torch.testing.assert_close(features["a"], torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
    assert result is targets
