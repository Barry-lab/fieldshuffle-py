"""`import fieldshuffle` (the package's old name) must keep working and give the same objects."""
import importlib


def test_fieldshuffle_alias_same_objects():
    import fieldshuffle
    import gridscore

    for name in ("sac", "gridness", "fast", "campaign", "shuffle", "fields", "master", "smoothing", "binning", "imgproc"):
        old = importlib.import_module("fieldshuffle." + name)
        assert old is importlib.import_module("gridscore." + name)
        assert getattr(fieldshuffle, name) is old
    from fieldshuffle.campaign import FieldShuffler
    from fieldshuffle.gridness import fast_gridness, gridness4
    from fieldshuffle.sac import xpearson

    assert FieldShuffler is gridscore.campaign.FieldShuffler
    assert gridness4 is gridscore.fs_gridness.gridness4 and fast_gridness is gridscore.fs_gridness.fast_gridness
    assert xpearson is gridscore.sac.xpearson
    assert fieldshuffle.__version__ == gridscore.__version__
