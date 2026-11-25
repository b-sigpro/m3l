# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import torch
from torch import nn


class AttentionHead(nn.Module):
    """Attention-based pooling head for weak predictions in SED.

    Args:
        n_channels (int): Number of input feature channels.
        n_class (int): Number of output classes.

    Returns:
        torch.Tensor: Weak (clip-level) predictions of shape ``[B, n_class]``.
    """

    def __init__(self, n_channels: int, n_class: int):
        super().__init__()
        self.attention_head = nn.Sequential(nn.Linear(n_channels, n_class), nn.Softmax(-1))

    def forward(self, h: torch.Tensor, y_strong: torch.Tensor):
        att = self.attention_head(h)
        return (att * y_strong).mean(1) / att.mean(1).clip(1e-6)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Convert legacy Conv1d weights for checkpoint compatibility.
        key = prefix + "attention_head.0.weight"
        if key in state_dict and state_dict[key].ndim == 3 and state_dict[key].shape[-1] == 1:
            state_dict[key] = state_dict[key].squeeze(-1)

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
