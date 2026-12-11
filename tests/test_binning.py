import numpy as np

from fieldshuffle.binning import bin_dwell, bin_position, bin_spikes, histnd


def test_histnd_1d_edges():
    # extent 4, bin 1 -> 4 bins.  0 -> eps -> bin 1; 1 -> bin 1 (n-1 < x <= n);
    # 1.0001 -> 2; 2 -> 2; 5 (> range) -> last bin 4; -1 -> clamped to 1; NaN dropped.
    x = np.array([0, 1, 1.0001, 2, 5, -1, np.nan])
    counts, bins = histnd(x, [[4]], [1])
    assert counts.shape == (4, 1)
    assert counts[:, 0].tolist() == [3, 2, 0, 1]
    assert bins[:6, 0].tolist() == [1, 1, 2, 2, 4, 1]
    assert np.isnan(bins[6, 0])


def test_histnd_exact_boundaries_and_nonint_bin():
    # bin 2.5, extent 10 -> 4 bins; 2.5 belongs to bin 1, 2.5000001 to bin 2, 10 to bin 4
    counts, _ = histnd(np.array([2.5, 2.5000001, 10.0, 7.5, 7.6]), [[10]], [2.5])
    assert counts[:, 0].tolist() == [1, 1, 1, 2]


def test_histnd_2d_repeats_and_min_row():
    data = np.array([[0.5, 0.5], [0.5, 0.5], [9.5, 1.5], [np.nan, 1.0]])
    counts, bins = histnd(data, [[10, 4]], [1, 1])
    assert counts.shape == (10, 4)
    assert counts[0, 0] == 2 and counts[9, 1] == 1 and counts.sum() == 3
    # second range row = minimum subtracted
    counts2, _ = histnd(data + 100, [[10, 4], [100, 100]], [1, 1])
    assert np.array_equal(counts, counts2)


def test_bin_position_yx_orientation_and_one_based_pos2use():
    xy = np.array([[0.5, 3.5], [3.5, 0.5], [3.5, 0.5]])  # (x, y)
    win = (0, 4, 0, 4)
    c, _ = bin_position(xy, win, 1.0)
    assert c.shape == (4, 4)
    assert c[3, 0] == 1  # x=0.5 -> col 0, y=3.5 -> row 3
    assert c[0, 3] == 2
    c2, _ = bin_position(xy, win, 1.0, pos2use=[1, 1, 3])  # 1-based, repeats counted
    assert c2[3, 0] == 2 and c2[0, 3] == 1 and c2.sum() == 3
    assert np.array_equal(bin_spikes(xy, win, 1.0, [1, 1, 3]), c2)
    assert np.allclose(bin_dwell(xy, win, 1.0, 50.0), c / 50.0)


def test_bin_position_nonsquare_window():
    win = (10, 16, 0, 4)  # width 6, height 4
    xy = np.array([[15.9, 3.9]])
    c, _ = bin_position(xy, win, 2.0)
    assert c.shape == (2, 3)  # rows = y bins, cols = x bins  (positions are not offset)
    assert c.sum() == 1 and c[1, 2] == 1  # x clamped to last col, y=3.9 -> row 1
