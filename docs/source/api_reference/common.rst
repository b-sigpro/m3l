Common packages
===============

Transformer blocks
------------------

.. currentmodule:: m3l.common.nn

.. autosummary::
    :toctree: generated/

    TransformerDecoderLayer
    TransformerEncoderLayer
    TupleSequential
    SingleOutputGRU
    LinearAct
    MultiLayerPerceptron

Learning rate schedulers
------------------------

.. currentmodule:: m3l.common.lr_schedulers

.. autosummary::
    :toctree: generated/

    ExponentialWarmupScheduler

Datamodules
-----------

.. currentmodule:: m3l.common.datamodules

.. autosummary::
    :toctree: generated/

    MultiDataModule
    SingleDataModule

Callbacks
---------

.. currentmodule:: m3l.common.callbacks

.. autosummary::
    :toctree: generated/

    EvalModeCallback
    ExponentialWarmupAnnealerCallback
    VisualizerCallback

Preprocessors
-------------

.. currentmodule:: m3l.common.preprocessors

.. autosummary::
    :toctree: generated/

    Preprocessor

Transforms
----------

.. currentmodule:: m3l.common.transforms

.. autosummary::
    :toctree: generated/

    BatchNormalize
    Clamp
    Concat
    GaussianNoise
    Mixup
    Normalize
    TimeRoll
    TimeWarp
