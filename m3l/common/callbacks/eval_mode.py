# Copyright (C) 2025 National Institute of Advanced Industrial Science and Technology (AIST)
# SPDX-License-Identifier: MIT

import lightning as lt


class EvalModeCallback(lt.Callback):
    """Set the specified submodules to evaluation mode at the start of training.

    Args:
        name (str | list[str]): Submodule name or list of names relative to the
            LightningModule. Dotted paths to nested submodules are supported.

    This callback does not change parameter gradient settings. Subsequent explicit calls
    to train() can change the mode again.
    """

    def __init__(self, name: str | list[str]):
        self.name = [name] if isinstance(name, str) else list(name)

    def on_train_start(self, trainer: lt.Trainer, pl_module: lt.LightningModule):
        for name in self.name:
            pl_module.get_submodule(name).eval()
