"""gridscore: grid-cell scores (autocorrelogram, gridness, field and time-shift shuffles).

Started as the Python port of the MATLAB field-shuffle analysis of Barry & Burgess (2017),
published as ``fieldshuffle`` (``import fieldshuffle`` still works as an alias).

Conventions used throughout the package
---------------------------------------
* Arrays are 0-based.  Wherever MATLAB's iteration order influences a result the
  MATLAB order is reproduced: ``find`` is column-major (Fortran) order, ``min``/``max``
  return the first index in column-major order, sorts are stable.
* Linear indices that mirror MATLAB index outputs (field peak index, ``shufInds``)
  are **0-based column-major** (``order='F'``) indices.
* Position-sample indices (``spk_pos``) are **1-based**, exactly as in MATLAB.
"""
from __future__ import annotations

__version__ = "0.2.0"

import sys as _sys

from . import fs_gridness as _fs_gridness

# The fs_fastGridness port lived in ``gridscore/gridness.py`` (``fieldshuffle.gridness``); the name
# ``gridscore.gridness`` is now the one-stop function below.  ``from gridscore.gridness import
# fast_gridness`` keeps working through this module alias; the module itself is gridscore.fs_gridness.
_sys.modules[__name__ + ".gridness"] = _fs_gridness

from .api import METHODS, autocorrelogram, gridness  # noqa: E402
from .campaign import FieldShuffler  # noqa: E402
from .master import identify_grid_cell, master_analysis, time_shuffle_spk_pos  # noqa: E402
from .maxradii import autocorrelogram_fft, max_over_radii  # noqa: E402
from .timeshift import ShiftShuffler, shift_index, shift_shuffle, time_shift_spikes  # noqa: E402

__all__ = [
    "METHODS",
    "gridness",
    "autocorrelogram",
    "autocorrelogram_fft",
    "max_over_radii",
    "FieldShuffler",
    "master_analysis",
    "identify_grid_cell",
    "time_shift_spikes",
    "time_shuffle_spk_pos",
    "shift_index",
    "shift_shuffle",
    "ShiftShuffler",
]
