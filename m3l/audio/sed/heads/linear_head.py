# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from torch import nn


class LinearHead(nn.Sequential):
    """Linear classification head for SED.

    Args:
        n_channels (int): Number of input feature channels.
        n_class (int): Number of output classes.
    """

    def __init__(self, n_channels: int, n_class: int):
        super().__init__(nn.Linear(n_channels, n_class), nn.Sigmoid())

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Convert legacy Conv1d weights for checkpoint compatibility.
        key = prefix + "0.weight"
        if key in state_dict and state_dict[key].ndim == 3 and state_dict[key].shape[-1] == 1:
            state_dict[key] = state_dict[key].squeeze(-1)

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
