# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Literal

from collections.abc import Iterable, Sequence

import torch
from torch import nn

from torchvision import tv_tensors
from torchvision.transforms import v2

from m3l.common.preprocessors._utils import as_keys
from m3l.common.preprocessors.preprocessor import Inputs, Targets


class TorchvisionTransform(nn.Module):
    """Apply one torchvision v2 transform jointly to selected inputs.

    Torchvision uses channel-first images and ``...TCHW`` videos. ``BTHWC`` is
    accepted as an explicit boundary layout and restored after the transform.
    """

    def __init__(
        self,
        transform: nn.Module,
        input_keys: str | Iterable[str] = "frames",
        layout: Literal["BTCHW", "BTHWC"] = "BTCHW",
        apply_on: Literal["always", "train", "eval"] = "always",
    ):
        super().__init__()
        self.transform = transform
        self.input_keys = as_keys(input_keys)
        self.layout = layout
        self.apply_on = apply_on

    def forward(
        self,
        inputs: Inputs,
        targets: Targets | None = None,
    ) -> tuple[Inputs, Targets | None]:
        if self.apply_on == "train" and not self.training:
            return inputs, targets
        if self.apply_on == "eval" and self.training:
            return inputs, targets

        inputs = dict(inputs)

        values = [self._to_torchvision(inputs[key]) for key in self.input_keys]
        transformed = self.transform(*values)

        if len(values) == 1:
            transformed = (transformed,)

        for key, value in zip(self.input_keys, transformed, strict=True):
            inputs[key] = self._from_torchvision(value)

        return inputs, targets

    def _to_torchvision(self, value: torch.Tensor) -> torch.Tensor:
        value = value.movedim(-1, -3) if self.layout == "BTHWC" else value
        return tv_tensors.Video(value)

    def _from_torchvision(self, value: torch.Tensor) -> torch.Tensor:
        value = value.as_subclass(torch.Tensor)
        return value.movedim(-3, -1) if self.layout == "BTHWC" else value


class Resize(TorchvisionTransform):
    def __init__(
        self,
        size: int | Sequence[int],
        input_keys: str | Iterable[str] = "frames",
        layout: Literal["BTCHW", "BTHWC"] = "BTCHW",
        **kwargs,
    ):
        super().__init__(v2.Resize(size, **kwargs), input_keys, layout)


class RandomCrop(TorchvisionTransform):
    def __init__(
        self,
        size: int | Sequence[int],
        input_keys: str | Iterable[str] = "frames",
        layout: Literal["BTCHW", "BTHWC"] = "BTCHW",
        **kwargs,
    ):
        super().__init__(v2.RandomCrop(size, **kwargs), input_keys, layout)
