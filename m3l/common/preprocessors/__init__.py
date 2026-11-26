# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any

from importlib import import_module

from m3l.common.preprocessors.preprocessor import Inputs, Preprocessor, Targets

__all__ = [
    "AmplitudeToDB",
    "BatchNormalize",
    "Clamp",
    "GaussianNoise",
    "Inputs",
    "MelSpectrogram",
    "Mixup",
    "Normalize",
    "Preprocessor",
    "RandomCrop",
    "Resize",
    "Scale",
    "SpecAugment",
    "Targets",
    "TimeRoll",
    "TimeWarp",
    "TorchvisionTransform",
]


# Resolve compatibility aliases only when requested. Eager imports would
# initialize the transform packages while they import the preprocessor types.
_COMPAT_MODULES = {
    "AmplitudeToDB": "m3l.audio.common.transforms",
    "MelSpectrogram": "m3l.audio.common.transforms",
    "Scale": "m3l.audio.common.transforms",
    "SpecAugment": "m3l.audio.common.transforms",
    "BatchNormalize": "m3l.common.transforms",
    "Clamp": "m3l.common.transforms",
    "GaussianNoise": "m3l.common.transforms",
    "Mixup": "m3l.common.transforms",
    "Normalize": "m3l.common.transforms",
    "TimeRoll": "m3l.common.transforms",
    "TimeWarp": "m3l.common.transforms",
    "RandomCrop": "m3l.visual.common.transforms",
    "Resize": "m3l.visual.common.transforms",
    "TorchvisionTransform": "m3l.visual.common.transforms",
}


def __getattr__(name: str) -> Any:
    if name not in _COMPAT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_COMPAT_MODULES[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
