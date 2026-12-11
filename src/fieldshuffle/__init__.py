"""Python port of the MATLAB field-shuffle grid-cell analysis (Barry & Burgess 2017).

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

__version__ = "0.1.0"
