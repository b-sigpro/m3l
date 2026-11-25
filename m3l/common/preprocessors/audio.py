# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Literal

from collections.abc import Iterable
from functools import partial

import numpy as np
from scipy.stats import truncnorm

import torch
from torch import nn
from torch.nn import functional as fn

import torchaudio

from m3l.common.preprocessors._utils import SameDomainTransform, as_keys
from m3l.common.preprocessors.preprocessor import Inputs, Targets


class MelSpectrogram(nn.Module):
    """Convert waveforms to mel spectrograms, dropping the waveform by default.

    ``power`` follows torchaudio: ``2.0`` is a power spectrogram (the default),
    while ``1.0`` produces the magnitude spectrogram used by the legacy code.
    The default output layout is ``BTF``; use ``BFT`` for torchaudio's layout.
    """

    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        input_key: str = "wav",
        output_key: str = "mel",
        power: float = 2.0,
        layout: Literal["BTF", "BFT"] = "BTF",
        drop_input: bool = True,
    ):
        super().__init__()
        self.input_key = input_key
        self.output_key = output_key
        self.layout = layout
        self.drop_input = drop_input
        self.transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            window_fn=partial(torch.hamming_window, periodic=False),
            power=power,
        )

    @torch.autocast("cuda", enabled=False)
    def forward(
        self,
        inputs: Inputs,
        targets: Targets | None = None,
    ) -> tuple[Inputs, Targets | None]:
        inputs = dict(inputs)

        mel = self.transform(inputs[self.input_key])
        if self.layout == "BTF":
            mel = mel.transpose(-2, -1)

        inputs[self.output_key] = mel
        if self.drop_input and self.output_key != self.input_key:
            inputs.pop(self.input_key)

        return inputs, targets


class AmplitudeToDB(nn.Module):
    """Convert a mel spectrogram to decibels, without clipping by default.

    Three-dimensional inputs are treated as batches of single-channel spectrograms.
    """

    def __init__(
        self,
        input_key: str = "mel",
        output_key: str = "logmel",
        stype: Literal["power", "magnitude"] = "power",
        top_db: float | None = None,
        amin: float = 1e-10,
        drop_input: bool = True,
    ):
        super().__init__()
        self.input_key = input_key
        self.output_key = output_key
        self.drop_input = drop_input
        self.transform = torchaudio.transforms.AmplitudeToDB(stype=stype, top_db=top_db)
        self.transform.amin = amin

    def forward(
        self,
        inputs: Inputs,
        targets: Targets | None = None,
    ) -> tuple[Inputs, Targets | None]:
        inputs = dict(inputs)

        value = inputs[self.input_key]
        # torchaudio treats 3-D inputs as unbatched multi-channel spectrograms.
        value = self.transform(value.unsqueeze(1)).squeeze(1) if value.ndim == 3 else self.transform(value)

        inputs[self.output_key] = value
        if self.drop_input and self.output_key != self.input_key:
            inputs.pop(self.input_key)

        return inputs, targets


class Scale(SameDomainTransform):
    def __init__(
        self,
        input_keys: str | Iterable[str] = "wav",
        normalize: Literal["std", "max", "none"] | bool = "std",
    ):
        super().__init__(input_keys)
        self.normalize = normalize

    def transform(self, wav: torch.Tensor) -> torch.Tensor:
        if self.normalize == "std":
            wav = wav / wav.square().mean(dim=-1, keepdim=True).sqrt().clip(1e-8)
        elif self.normalize == "max":
            wav = wav / wav.abs().amax(dim=-1, keepdim=True).clip(1e-8)

        if self.training:
            shape = (wav.shape[0],) + (1,) * (wav.ndim - 1)
            scale = truncnorm(-np.log(3), np.log(3), 0, 1).rvs(shape)
            wav = wav * torch.as_tensor(scale, dtype=wav.dtype, device=wav.device).exp()

        return wav


class Clamp(SameDomainTransform):
    def __init__(
        self,
        input_keys: str | Iterable[str] = "logmel",
        value: float = 6,
        min_value: float | None = None,
        max_value: float | None = None,
    ):
        super().__init__(input_keys)
        self.value = value
        self.min_value = -value if min_value is None else min_value
        self.max_value = value if max_value is None else max_value

    def transform(self, value: torch.Tensor) -> torch.Tensor:
        return value.clip(self.min_value, self.max_value)


class GaussianNoise(SameDomainTransform):
    def __init__(
        self,
        input_keys: str | Iterable[str] = "logmel",
        max_scale: float = 0.2,
    ):
        super().__init__(input_keys)
        self.max_scale = max_scale

    def transform(self, value: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return value

        shape = (value.shape[0],) + (1,) * (value.ndim - 1)
        scale = self.max_scale * torch.rand(shape, device=value.device)

        return value + scale * torch.randn_like(value)


class SpecAugment(SameDomainTransform):
    def __init__(
        self,
        input_keys: str | Iterable[str] = "logmel",
        freq_dim: int = -1,
        time_dim: int = -2,
        **kwargs,
    ):
        super().__init__(input_keys)
        self.freq_dim = freq_dim
        self.time_dim = time_dim
        self.augment = torchaudio.transforms.SpecAugment(**kwargs)

    def transform(self, value: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return value

        freq_dim, time_dim = self.freq_dim % value.ndim, self.time_dim % value.ndim
        ordered = value.movedim((freq_dim, time_dim), (-2, -1))

        return self.augment(ordered).movedim((-2, -1), (freq_dim, time_dim))


class BatchNormalize(SameDomainTransform):
    def __init__(
        self,
        num_channels: int,
        input_keys: str | Iterable[str] = "logmel",
        channel_dim: int = -1,
    ):
        super().__init__(input_keys)
        self.channel_dim = channel_dim
        self.bn = nn.BatchNorm1d(num_channels)

    def transform(self, value: torch.Tensor) -> torch.Tensor:
        channel_dim = self.channel_dim % value.ndim
        value = value.movedim(channel_dim, 1)
        value = self.bn(value)

        return value.movedim(1, channel_dim)


class Normalize(SameDomainTransform):
    running_mean: torch.Tensor
    running_power: torch.Tensor
    num_updates: torch.Tensor

    def __init__(
        self,
        num_channels: int,
        input_keys: str | Iterable[str] = "logmel",
        channel_dim: int = -1,
        momentum: float = 0.99,
        max_updates: int | None = None,
    ):
        super().__init__(input_keys)
        self.channel_dim = channel_dim
        self.momentum = momentum
        self.max_updates = max_updates

        self.register_buffer("running_mean", torch.zeros(num_channels))
        self.register_buffer("running_power", torch.ones(num_channels))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Older checkpoints do not contain num_updates. Treat them as having zero updates
        # rather than assuming that their running statistics have already converged.
        if (key := prefix + "num_updates") not in state_dict:
            state_dict[key] = self.num_updates

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def transform(self, value: torch.Tensor) -> torch.Tensor:
        channel_dim = self.channel_dim % value.ndim
        reduce_dims = tuple(dim for dim in range(value.ndim) if dim != channel_dim)

        if self.training and (self.max_updates is None or self.num_updates < self.max_updates):
            mean = value.mean(reduce_dims).detach()
            power = value.square().mean(reduce_dims).detach()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(mean, torch.distributed.ReduceOp.AVG)
                torch.distributed.all_reduce(power, torch.distributed.ReduceOp.AVG)

            self.running_mean.mul_(self.momentum).add_(mean, alpha=1 - self.momentum)
            self.running_power.mul_(self.momentum).add_(power, alpha=1 - self.momentum)
            self.num_updates.add_(1)

        shape = [1] * value.ndim
        shape[channel_dim] = -1

        mean = self.running_mean.view(shape)
        scale = (self.running_power - self.running_mean.square()).clip(1e-6).sqrt().view(shape)

        return (value - mean) / scale


class Mixup(nn.Module):
    def __init__(
        self,
        input_keys: str | Iterable[str],
        target_keys: str | Iterable[str] = (),
        beta: float = 0.2,
        hard: bool = False,
        p: float = 0.5,
    ):
        super().__init__()
        self.input_keys = as_keys(input_keys)
        self.target_keys = as_keys(target_keys)
        self.beta = beta
        self.hard = hard
        self.p = p

    def forward(
        self,
        inputs: Inputs,
        targets: Targets | None = None,
    ) -> tuple[Inputs, Targets | None]:
        if not self.training or np.random.random() >= self.p:
            return inputs, targets

        inputs, targets = dict(inputs), None if targets is None else dict(targets)

        reference = inputs[self.input_keys[0]]
        permutation = torch.arange(
            reference.shape[0] - 1,
            -1,
            -1,
            device=reference.device,
        )
        weight = torch.as_tensor(
            np.random.beta(self.beta, self.beta, reference.shape[0]),
            device=reference.device,
            dtype=reference.dtype,
        )

        for key in self.input_keys:
            inputs[key] = self._mix(inputs[key], permutation, weight)

        if targets is not None:
            for key in self.target_keys:
                targets[key] = (
                    torch.maximum(targets[key], targets[key][permutation])
                    if self.hard
                    else self._mix(targets[key], permutation, weight)
                )

        return inputs, targets

    @staticmethod
    def _mix(value: torch.Tensor, permutation: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        weight = weight.view((-1,) + (1,) * (value.ndim - 1))
        return weight * value + (1 - weight) * value[permutation]


class TimeRoll(nn.Module):
    """Roll input features and targets together along configurable time axes."""

    def __init__(
        self,
        input_dims: dict[str, int],
        target_dims: dict[str, int] | None = None,
    ):
        super().__init__()
        self.input_dims = input_dims
        self.target_dims = target_dims or {}

    def forward(
        self,
        inputs: Inputs,
        targets: Targets | None = None,
    ) -> tuple[Inputs, Targets | None]:
        if not self.training:
            return inputs, targets

        inputs, targets = dict(inputs), None if targets is None else dict(targets)
        fraction = float(np.random.uniform(0, 1))

        for key, dim in self.input_dims.items():
            shift = int(fraction * inputs[key].shape[dim])
            inputs[key] = torch.roll(inputs[key], shift, dims=dim)

        if targets is not None:
            for key, dim in self.target_dims.items():
                shift = int(fraction * targets[key].shape[dim])
                targets[key] = torch.roll(targets[key], shift, dims=dim)

        return inputs, targets


class TimeWarp(nn.Module):
    """Warp input features and targets with one shared relative time mapping."""

    def __init__(
        self,
        input_dims: dict[str, int],
        target_dims: dict[str, int] | None = None,
    ):
        super().__init__()
        self.input_dims = input_dims
        self.target_dims = target_dims or {}

    def forward(
        self,
        inputs: Inputs,
        targets: Targets | None = None,
    ) -> tuple[Inputs, Targets | None]:
        if not self.training:
            return inputs, targets

        inputs, targets = dict(inputs), None if targets is None else dict(targets)

        source_fraction = float(np.random.uniform(0.4, 0.6))
        destination_fraction = source_fraction + float(np.random.uniform(-0.1, 0.1))

        for key, dim in self.input_dims.items():
            inputs[key] = self._warp(inputs[key], dim, source_fraction, destination_fraction)

        if targets is not None:
            for key, dim in self.target_dims.items():
                targets[key] = self._warp(targets[key], dim, source_fraction, destination_fraction)

        return inputs, targets

    @staticmethod
    def _warp(
        value: torch.Tensor,
        dim: int,
        source_fraction: float,
        destination_fraction: float,
    ) -> torch.Tensor:
        dim %= value.ndim
        ordered = value.movedim(dim, -1)

        length = ordered.shape[-1]
        source = int(source_fraction * length)
        destination = int(destination_fraction * length)

        flat = ordered.reshape(1, -1, length)

        left = fn.interpolate(
            flat[..., :source],
            size=destination,
            mode="linear",
            align_corners=False,
        )
        right = fn.interpolate(
            flat[..., source:],
            size=length - destination,
            mode="linear",
            align_corners=False,
        )

        return torch.cat((left, right), dim=-1).reshape(ordered.shape).movedim(-1, dim)
