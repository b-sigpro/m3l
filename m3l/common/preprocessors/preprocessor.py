# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any, overload

from torch import nn

Inputs = dict[str, Any]
Targets = dict[str, Any]


class Preprocessor(nn.Module):
    """Apply a sequence of dictionary transforms.

    A transform receives ``(inputs, targets)`` and returns the same pair.  Public
    callers may either pass an input dictionary or use keyword arguments.
    """

    def __init__(self, transforms: list[nn.Module] | None = None):
        super().__init__()
        self.transforms = nn.ModuleList(transforms or [])

    @overload
    def forward(
        self,
        inputs: Inputs | None = None,
        targets: None = None,
        **kwargs: Any,
    ) -> Inputs: ...

    @overload
    def forward(
        self,
        inputs: Inputs | None,
        targets: Targets,
        **kwargs: Any,
    ) -> tuple[Inputs, Targets]: ...

    def forward(
        self,
        inputs: Inputs | None = None,
        targets: Targets | None = None,
        **kwargs: Any,
    ) -> Inputs | tuple[Inputs, Targets]:
        has_targets = targets is not None

        if inputs is not None and kwargs:
            raise TypeError("Pass either an inputs dictionary or keyword inputs, not both.")

        features = dict(kwargs) if inputs is None else dict(inputs)
        processed_targets = None if targets is None else dict(targets)

        for transform in self.transforms:
            features, processed_targets = transform(features, processed_targets)

        return (features, processed_targets) if has_targets else features
