# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import torch

from m3l.common.transforms import Concat


def test_concat():
    targets = {"label": torch.tensor([1])}
    features, result = Concat(("a", "b"), "a")({"a": torch.ones(1, 2, 1), "b": torch.zeros(1, 2, 1)}, targets)
    assert set(features) == {"a"}
    torch.testing.assert_close(features["a"], torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]))
    assert result is targets
