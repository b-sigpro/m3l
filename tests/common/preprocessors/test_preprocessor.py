# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import torch
from torch import nn

from m3l.common.preprocessors import Preprocessor


class AddOne(nn.Module):
    def forward(self, inputs, targets=None):
        inputs = dict(inputs)
        inputs["value"] = inputs["value"] + 1
        return inputs, targets


def test_preprocessor_accepts_dict_and_keywords():
    preprocessor = Preprocessor([AddOne()])

    assert preprocessor({"value": 1}) == {"value": 2}
    assert preprocessor(value=1) == {"value": 2}


def test_preprocessor_returns_copied_targets_when_supplied():
    inputs = {"value": 1}
    targets = {"label": torch.tensor([1])}

    features, processed_targets = Preprocessor()(inputs, targets)

    assert features == inputs
    assert processed_targets == targets
    assert features is not inputs
    assert processed_targets is not targets


def test_preprocessor_applies_transforms_in_order():
    assert Preprocessor([AddOne(), AddOne()])(value=1) == {"value": 3}
