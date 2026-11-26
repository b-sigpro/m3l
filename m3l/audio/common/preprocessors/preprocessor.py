# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from typing import Any, overload

from functools import partial
import warnings

import torch
from torch import nn

from torchaudio.transforms import AmplitudeToDB, MelSpectrogram

from m3l.common.nn import TupleSequential
from m3l.common.preprocessors.preprocessor import Inputs, Targets


class Preprocessor(nn.Module):
    """
    Preprocessor for audio data that applies a series of transformations to the waveform
    and computes the mel spectrogram and log-mel spectrogram.

    Args:
        sample_rate (int): Sample rate of the audio.
        n_fft (int): Size of the FFT window.
        hop_length (int): Number of samples between successive frames.
        n_mels (int): Number of mel frequency bins.
        wav_transforms (list[nn.Module], optional): List of transformations to apply to the waveform.
        mel_transforms (list[nn.Module], optional): List of transformations to apply to the mel spectrogram.
        logmel_transforms (list[nn.Module], optional): List of transformations to apply to the log-mel spectrogram.

    Returns:
        Inputs: A dictionary containing the waveform, mel spectrogram, and log-mel spectrogram.
        tuple[Inputs, Targets]: Features and updated targets when targets are supplied.
    """

    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        wav_transforms: list[nn.Module] | None = None,
        mel_transforms: list[nn.Module] | None = None,
        logmel_transforms: list[nn.Module] | None = None,
    ):
        super().__init__()
        warnings.warn(
            "m3l.audio.common.preprocessors.Preprocessor is deprecated. "
            "Use m3l.common.preprocessors.Preprocessor instead.",
            FutureWarning,
            stacklevel=2,
        )

        self.mel = MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            window_fn=partial(torch.hamming_window, periodic=False),
            power=1,
        )

        self.to_db = AmplitudeToDB(stype="amplitude")
        self.to_db.amin = 1e-5

        self.wav_transforms = TupleSequential(*wav_transforms if wav_transforms is not None else [])
        self.mel_transforms = TupleSequential(*mel_transforms if mel_transforms is not None else [])
        self.logmel_transforms = TupleSequential(*logmel_transforms if logmel_transforms is not None else [])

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

    @torch.autocast("cuda", enabled=False)
    def forward(
        self,
        inputs: Inputs | None = None,
        targets: Targets | None = None,
        **kwargs: Any,
    ) -> Inputs | tuple[Inputs, Targets]:
        if inputs is not None and kwargs:
            raise TypeError("Pass either an inputs dictionary or keyword inputs, not both.")

        features = dict(kwargs) if inputs is None else dict(inputs)
        processed_targets = None if targets is None else dict(targets)
        wav = features["wav"]
        y = None if processed_targets is None else processed_targets.get("y")

        if y is not None and y.ndim == 3:
            y = y.transpose(-2, -1)

        wav, y = self.wav_transforms(wav, y)

        x, y = self.mel_transforms(self.mel(wav), y)

        logx, y = self.logmel_transforms(self.to_db(x).clamp(-50, 80), y)

        features.update(wav=wav, x=x.transpose(-2, -1), logx=logx.transpose(-2, -1))
        if processed_targets is not None:
            if "y" in processed_targets:
                processed_targets["y"] = y.transpose(-2, -1) if y is not None and y.ndim == 3 else y
            return features, processed_targets

        return features
