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
