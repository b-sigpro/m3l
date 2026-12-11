# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

from torch import nn

import lightning as lt

import pytest

from m3l.common.callbacks import EvalModeCallback


@pytest.mark.parametrize("name", ["encoder.0", ["encoder.0", "encoder.1"]])
def test_eval_mode(name):
    module = lt.LightningModule()
    module.encoder = nn.Sequential(nn.Dropout(), nn.Dropout())
    module.head = nn.Linear(2, 2)
    callback = EvalModeCallback(name)
    trainer = lt.Trainer(logger=False, enable_checkpointing=False)

    module.train()
    callback.on_train_start(trainer, module)
    assert not module.encoder[0].training
    assert module.encoder[1].training == isinstance(name, str)
    assert module.head.training
    assert module.head.weight.requires_grad


def test_eval_mode_nested_training():
    module = lt.LightningModule()
    module.encoder = nn.Sequential(nn.Dropout())
    module.encoder.eval()
    module.encoder[0].train()
    callback = EvalModeCallback("encoder")
    trainer = lt.Trainer(logger=False, enable_checkpointing=False)

    callback.on_train_start(trainer, module)

    assert not module.encoder[0].training
