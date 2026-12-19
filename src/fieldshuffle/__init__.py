"""Compatibility alias for :mod:`gridscore`.

This package was published as ``fieldshuffle`` (repository ``fieldshuffle-py``) and is now
called ``gridscore``. ``import fieldshuffle`` and ``from fieldshuffle.<module> import ...``
keep working and return the very same objects as ``gridscore`` (no copies, identical outputs).
New code should ``import gridscore``.
"""
import importlib as _importlib
import sys as _sys

import gridscore as _gridscore
from gridscore import *  # noqa: F401,F403

_SUBMODULES = (
    "_util", "binning", "campaign", "fast", "fields", "gridness", "imgproc", "master",
    "parallel", "sac", "shuffle", "smoothing", "synth", "synth_analysis",
)
for _name in _SUBMODULES:
    _mod = _importlib.import_module("gridscore." + _name)
    _sys.modules[__name__ + "." + _name] = _mod
    globals()[_name] = _mod

__version__ = _gridscore.__version__
