Audio packages
==============

Common
------

Datasets
^^^^^^^^

.. currentmodule:: m3l.audio.common.datasets

.. autosummary::
    :toctree: generated/

    ClipLabeledHDF5Dataset
    FrameLabeledHDF5Dataset
    UnlabeledHDF5Dataset

Postprocessors
^^^^^^^^^^^^^^

.. currentmodule:: m3l.audio.common.postprocessors

.. autosummary::
    :toctree: generated/

    MedianFilter

Transforms
^^^^^^^^^^

.. currentmodule:: m3l.audio.common.transforms

.. autosummary::
    :toctree: generated/

    AmplitudeToDB
    MelSpectrogram
    Scale
    SpecAugment

Legacy preprocessors
^^^^^^^^^^^^^^^^^^^^

The old audio preprocessor and its tensor transforms are retained for
checkpoint and configuration compatibility. New configurations should use
:class:`m3l.common.preprocessors.Preprocessor` with the new transforms.

Encoders
^^^^^^^^

.. currentmodule:: m3l.audio.common.encoders

.. autosummary::
    :toctree: generated/

    BEATsModel
    CNN14
    CRNN
    

Sound event detection (SED)
---------------------------

Callbacks
^^^^^^^^^

.. currentmodule:: m3l.audio.sed.callbacks

.. autosummary::
    :toctree: generated/

    VisualizerCallback

Heads
^^^^^

.. currentmodule:: m3l.audio.sed.heads

.. autosummary::
    :toctree: generated/

    AttentionHead
    LinearHead

Models
^^^^^^

.. currentmodule:: m3l.audio.sed.models

.. autosummary::
    :toctree: generated/

    StrongSEDModel
    StrongWeakSEDModel

Tasks
^^^^^

.. currentmodule:: m3l.audio.sed.tasks

.. autosummary::
    :toctree: generated/

    SEDTask
    WeakEMASEDTask

Tagging
-------

Callbacks
^^^^^^^^^

.. currentmodule:: m3l.audio.tagging.callbacks

.. autosummary::
    :toctree: generated/

    VisualizerCallback

Models
^^^^^^

.. currentmodule:: m3l.audio.tagging.models

.. autosummary::
    :toctree: generated/

    CNN14
    TaggingModel

Tasks
^^^^^

.. currentmodule:: m3l.audio.tagging.tasks

.. autosummary::
    :toctree: generated/

    tagging_task.TaggingTask

Inference
---------

The ``m3l.audio.sed.pipelines.detect`` module provides a command-line interface for
sound event detection on individual audio files or batches of files.

.. code-block:: bash

    python -m m3l.audio.sed.pipelines.detect --help
