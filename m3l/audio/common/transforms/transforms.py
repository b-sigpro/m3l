# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Literal

from collections.abc import Iterable
from functools import partial

import numpy as np
from scipy.stats import truncnorm

import torch
from torch import nn

import torchaudio

from m3l.common.preprocessors._utils import SameDomainTransform
from m3l.common.preprocessors.preprocessor import Inputs, Targets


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
        if value.ndim == 3:
            value = self.transform(value.unsqueeze(1)).squeeze(1)
        elif value.ndim == 4:
            value = self.transform(value.movedim(-1, 1)).movedim(1, -1)
        else:
            value = self.transform(value)

        inputs[self.output_key] = value
        if self.drop_input and self.output_key != self.input_key:
            inputs.pop(self.input_key)

        return inputs, targets


class MelSpectrogram(nn.Module):
    """Convert waveforms to mel spectrograms, dropping the waveform by default.

    ``power`` follows torchaudio: ``2.0`` is a power spectrogram (the default),
    while ``1.0`` produces the magnitude spectrogram used by the legacy code.
    Inputs are (B, T) or (B, T, M). Outputs are (B, T, F) or (B, T, F, M).
    With ``layout="BFT"``, frequency precedes time; microphones remain last.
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

        wav = inputs[self.input_key]
        multichannel = wav.ndim == 3
        mel = self.transform(wav.transpose(1, 2) if multichannel else wav)
        if self.layout == "BTF":
            mel = mel.transpose(-2, -1)
        if multichannel:
            mel = mel.movedim(1, -1)

        inputs[self.output_key] = mel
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
            wav = wav / wav.square().mean(dim=1, keepdim=True).sqrt().clip(1e-8)
        elif self.normalize == "max":
            wav = wav / wav.abs().amax(dim=1, keepdim=True).clip(1e-8)

        if self.training:
            shape = (wav.shape[0],) + (1,) * (wav.ndim - 1)
            scale = truncnorm(-np.log(3), np.log(3), 0, 1).rvs(shape)
            wav = wav * torch.as_tensor(scale, dtype=wav.dtype, device=wav.device).exp()

        return wav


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
