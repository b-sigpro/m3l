# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from collections.abc import Iterable

import numpy as np

import torch
from torch import nn
from torch.nn import functional as fn

from m3l.common.preprocessors._utils import SameDomainTransform, as_keys
from m3l.common.preprocessors.preprocessor import Inputs, Targets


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
        shape = value.shape
        if value.ndim > 3:
            value = value.flatten(start_dim=2)
        value = self.bn(value).reshape(shape)

        return value.movedim(1, channel_dim)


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


class Concat(nn.Module):
    """Concatenate input tensors along the last dimension by default."""

    def __init__(
        self,
        input_keys: Iterable[str],
        output_key: str,
        dim: int = -1,
        drop_input: bool = True,
    ):
        super().__init__()
        self.input_keys = tuple(input_keys)
        if not self.input_keys:
            raise ValueError("Concat requires at least one input key.")
        self.output_key = output_key
        self.dim = dim
        self.drop_input = drop_input

    def forward(self, inputs: Inputs, targets: Targets | None = None) -> tuple[Inputs, Targets | None]:
        inputs = dict(inputs)
        inputs[self.output_key] = torch.cat([inputs[key] for key in self.input_keys], dim=self.dim)
        if self.drop_input:
            for key in self.input_keys:
                if key != self.output_key:
                    inputs.pop(key)

        return inputs, targets
