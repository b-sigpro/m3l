# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import torch

from torchvision.transforms import v2

import pytest

from m3l.visual.common.transforms import RandomCrop, Resize, TorchvisionTransform


@pytest.mark.parametrize(
    "layout, shape, expected",
    [
        ("BTCHW", (2, 3, 3, 8, 9), (2, 3, 3, 4, 5)),
        ("BTHWC", (2, 3, 8, 9, 3), (2, 3, 4, 5, 3)),
    ],
)
@pytest.mark.parametrize("factory", [Resize, RandomCrop])
def test_spatial_transforms(layout, shape, expected, factory):
    features, targets = factory((4, 5), layout=layout)({"frames": torch.rand(shape)})

    assert set(features) == {"frames"}
    assert features["frames"].shape == expected
    assert targets is None


def test_random_crop_is_shared_between_selected_inputs():
    frames = torch.rand(2, 3, 8, 9, 3)
    transform = RandomCrop((4, 5), input_keys=("left", "right"), layout="BTHWC")

    features, _ = transform({"left": frames, "right": frames.clone()})

    assert torch.equal(features["left"], features["right"])


@pytest.mark.parametrize(
    "apply_on, training, applied",
    [("train", True, True), ("train", False, False), ("eval", True, False), ("eval", False, True)],
)
def test_torchvision_transform_apply_on(apply_on, training, applied):
    frames = torch.rand(2, 3, 3, 8, 9)
    transform = TorchvisionTransform(v2.Resize((4, 5)), apply_on=apply_on).train(training)
    features, _ = transform({"frames": frames})

    assert features["frames"].shape == ((2, 3, 3, 4, 5) if applied else frames.shape)
    if not applied:
        torch.testing.assert_close(features["frames"], frames)
