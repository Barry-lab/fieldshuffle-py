import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

REFDATA = Path(__file__).resolve().parents[1] / "refdata"


def pytest_collection_modifyitems(config, items):
    if not (REFDATA / "firstCellFig1.mat").exists():
        skip = pytest.mark.skip(reason="refdata/firstCellFig1.mat not available")
        for it in items:
            if "ref" in it.keywords:
                it.add_marker(skip)
