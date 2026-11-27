# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import numpy as np

import torch

import pytest

from m3l.audio.common.transforms import (
    AmplitudeToDB,
    MelSpectrogram,
    Scale,
    SpecAugment,
)
from m3l.common.transforms import (
    BatchNormalize,
    Clamp,
    GaussianNoise,
    Mixup,
    Normalize,
    TimeRoll,
    TimeWarp,
)


@pytest.mark.parametrize("layout, shape", [("BTF", (2, 101, 64)), ("BFT", (2, 64, 101))])
def test_mel_spectrogram(layout, shape):
    transform = MelSpectrogram(sample_rate=16_000, n_fft=400, hop_length=160, n_mels=64, layout=layout)
    features, targets = transform({"wav": torch.randn(2, 16_000)})

    assert set(features) == {"mel"}
    assert features["mel"].shape == shape
    assert torch.isfinite(features["mel"]).all()
    assert transform.transform.power == 2.0
    assert targets is None


def test_amplitude_to_db():
    mel = torch.rand(2, 32, 8)
    features, targets = AmplitudeToDB()({"mel": mel})

    assert set(features) == {"logmel"}
    assert features["logmel"].shape == mel.shape
    assert torch.isfinite(features["logmel"]).all()
    assert targets is None


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("normalize", ["std", "max", "none"])
def test_scale(training, normalize):
    wav = torch.randn(2, 160)
    features, targets = Scale(normalize=normalize).train(training)({"wav": wav})

    assert set(features) == {"wav"}
    assert features["wav"].shape == wav.shape
    assert torch.isfinite(features["wav"]).all()
    assert targets is None


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize(
    "factory",
    [
        Clamp,
        GaussianNoise,
        lambda: SpecAugment(n_time_masks=1, time_mask_param=4, n_freq_masks=1, freq_mask_param=2),
        lambda: BatchNormalize(num_channels=8),
        lambda: Normalize(num_channels=8),
    ],
)
def test_same_domain_transforms(factory, training):
    logmel = torch.randn(2, 32, 8)
    features, targets = factory().train(training)({"logmel": logmel})

    assert set(features) == {"logmel"}
    assert features["logmel"].shape == logmel.shape
    assert torch.isfinite(features["logmel"]).all()
    assert targets is None


def test_clamp_value_range():
    features, _ = Clamp(value=2)({"logmel": torch.tensor([-3.0, 0.0, 3.0])})

    torch.testing.assert_close(features["logmel"], torch.tensor([-2.0, 0.0, 2.0]))


def test_mixup_uses_shared_weights(monkeypatch):
    monkeypatch.setattr("numpy.random.beta", lambda *args: np.full(2, 0.25))
    transform = Mixup(input_keys=("audio", "frames"), target_keys="y", p=1.0)
    value = torch.tensor([[0.0], [4.0]])

    features, targets = transform({"audio": value, "frames": value.clone()}, {"y": value.clone()})

    expected = torch.tensor([[3.0], [1.0]])
    assert set(features) == {"audio", "frames"}
    assert set(targets) == {"y"}
    for result in (features["audio"], features["frames"], targets["y"]):
        torch.testing.assert_close(result, expected)


def test_time_roll_uses_shared_fraction_for_features_and_targets(monkeypatch):
    monkeypatch.setattr("numpy.random.uniform", lambda *_: 0.5)
    transform = TimeRoll(input_dims={"audio": 1, "frames": 1}, target_dims={"events": 1})
    inputs = {
        "audio": torch.arange(8).reshape(1, 8, 1),
        "frames": torch.arange(4).reshape(1, 4, 1),
    }
    targets = {"events": torch.arange(6).reshape(1, 6)}

    features, targets = transform(inputs, targets)

    assert features["audio"][0, :, 0].tolist() == [4, 5, 6, 7, 0, 1, 2, 3]
    assert features["frames"][0, :, 0].tolist() == [2, 3, 0, 1]
    assert targets["events"][0].tolist() == [3, 4, 5, 0, 1, 2]


def test_time_warp_uses_shared_mapping(monkeypatch):
    fractions = iter((0.5, 0.1))
    monkeypatch.setattr("numpy.random.uniform", lambda *args: next(fractions))
    transform = TimeWarp(input_dims={"audio": 1, "frames": 1}, target_dims={"y": 1})
    value = torch.arange(20, dtype=torch.float32).reshape(1, 20)

    features, targets = transform({"audio": value, "frames": value.clone()}, {"y": value.clone()})

    assert features["audio"].shape == value.shape
    assert not torch.equal(features["audio"], value)
    torch.testing.assert_close(features["audio"], features["frames"])
    torch.testing.assert_close(features["audio"], targets["y"])


@pytest.mark.parametrize(
    "factory",
    [
        GaussianNoise,
        lambda: SpecAugment(n_time_masks=1, time_mask_param=4, n_freq_masks=1, freq_mask_param=2),
        lambda: Mixup(input_keys="logmel", target_keys="y", p=1.0),
        lambda: TimeRoll(input_dims={"logmel": 1}, target_dims={"y": 1}),
        lambda: TimeWarp(input_dims={"logmel": 1}, target_dims={"y": 1}),
    ],
)
def test_augmentation_is_disabled_in_eval(factory):
    value = torch.randn(2, 32, 8)
    features, targets = factory().eval()({"logmel": value}, {"y": value.clone()})

    torch.testing.assert_close(features["logmel"], value)
    torch.testing.assert_close(targets["y"], value)


def test_multichannel_batch_normalize():
    value = torch.randn(2, 16, 8, 4)
    features, _ = BatchNormalize(8, channel_dim=-2)({"logmel": value})
    assert features["logmel"].shape == value.shape
    torch.testing.assert_close(features["logmel"].mean(dim=(0, 1, 3)), torch.zeros(8), atol=1e-6, rtol=0)


@pytest.mark.parametrize("layout, shape", [("BTF", (2, 101, 64, 4)), ("BFT", (2, 64, 101, 4))])
def test_multichannel_mel_spectrogram(layout, shape):
    transform = MelSpectrogram(sample_rate=16_000, n_fft=400, hop_length=160, n_mels=64, layout=layout)
    wav = torch.randn(2, 16_000, 4)
    features, _ = transform({"wav": wav})
    assert features["mel"].shape == shape
    for m in range(4):
        expected, _ = transform({"wav": wav[..., m]})
        torch.testing.assert_close(features["mel"][..., m], expected["mel"])
