# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any

from collections.abc import Iterable

from torch import nn

from m3l.common.preprocessors.preprocessor import Inputs, Targets


def as_keys(keys: str | Iterable[str]) -> tuple[str, ...]:
    return (keys,) if isinstance(keys, str) else tuple(keys)


class SameDomainTransform(nn.Module):
    """Base class for transforms which replace values without renaming them."""

    def __init__(self, input_keys: str | Iterable[str]):
        super().__init__()
        self.input_keys = as_keys(input_keys)

    def transform(self, value: Any) -> Any:
        raise NotImplementedError

    def forward(
        self,
        inputs: Inputs,
        targets: Targets | None = None,
    ) -> tuple[Inputs, Targets | None]:
        inputs = dict(inputs)

        for key in self.input_keys:
            inputs[key] = self.transform(inputs[key])

        return inputs, targets
