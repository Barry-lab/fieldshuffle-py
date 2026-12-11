import numpy as np

from fieldshuffle.fields import bin_memb_loc, fix_watershed, segment_fields


def test_fix_watershed_tie_goes_to_first_colmajor_neighbour():
    # ridge at (1,1): left=1, up=3, down=4, right=2
    ws = np.array([[1, 3, 2], [1, 0, 2], [1, 4, 2]])
    rm = np.zeros((3, 3))
    rm[1, 1] = 5
    rm[1, 0] = 9  # left diff 4
    rm[0, 1] = 6  # up diff 1
    rm[2, 1] = 9  # down diff 4
    rm[1, 2] = 4  # right diff 1   -> tie up/right; up has the smaller column-major index
    assert fix_watershed(rm, ws)[1, 1] == 3
    rm[1, 0] = 4  # now left/up/right tie at 1 -> left (smallest col-major index)
    assert fix_watershed(rm, ws)[1, 1] == 1


def test_fix_watershed_is_not_progressive_and_nan_fallback():
    # (0,0) is the only labelled bin; ridge bins elsewhere. Candidate neighbours are only
    # taken from the ORIGINAL labelling: (1,1)/(0,2)/(2,2) have no labelled 4-neighbour.
    ws = np.array([[7, 0, 0], [0, 0, 0], [0, 0, 0]])
    rm = np.arange(9.0).reshape(3, 3)
    new = fix_watershed(rm, ws)
    assert new[0, 1] == 7 and new[1, 0] == 7  # have a labelled neighbour
    assert new[1, 1] == 7  # no candidate -> MATLAB min() index 1 -> wsAl(1,1) = 7
    assert (new == 7).all()
    # fallback label can be 0 itself
    ws2 = np.zeros((3, 3), int)
    ws2[2, 2] = 5
    new2 = fix_watershed(np.zeros((3, 3)), ws2)
    assert new2[0, 0] == 0 and new2[2, 1] == 5 and new2[1, 2] == 5


def hand_field_setup():
    ws = np.array([[1, 1, 2, 2]] * 4)
    rm = np.zeros((4, 4))
    rm[1, 1] = 2.0  # peak A, linear idx 1 + 4*1 = 5
    rm[2, 2] = 3.0  # peak B, linear idx 2 + 4*2 = 10
    return ws, rm


def test_bin_memb_loc_hand():
    ws, rm = hand_field_setup()
    A, B = bin_memb_loc(ws, rm)
    assert (A.label, A.peak, B.label, B.peak) == (1, 5, 2, 10)
    assert A.other.tolist() == [0, 1, 2, 3, 4, 6, 7]  # column-major ascending
    assert B.other.tolist() == [8, 9, 11, 12, 13, 14, 15]
    # offsets (dI,dJ) rel. to peak A (1,1); theta,r = cart2pol(dJ,-dI)
    th = [3 * np.pi / 4, np.pi, -3 * np.pi / 4, np.arctan2(-2, -1), np.pi / 2, -np.pi / 2, -np.pi / 2]
    r = [np.sqrt(2), 1, np.sqrt(2), np.sqrt(5), 1, 1, 2]
    # atan2(-0.0, -1) = -pi in IEEE/MATLAB (bin 1 has dI = 0 -> -dI = -0): compare mod 2pi
    m2 = lambda t: np.mod(np.round(t, 12), 2 * np.pi)
    assert np.allclose(m2(A.theta), m2(np.array(th))) and np.allclose(A.r, r)
    th = [np.pi / 2, np.pi / 2, -np.pi / 2, np.arctan2(2, 1), np.pi / 4, 0, -np.pi / 4]
    r = [2, 1, 1, np.sqrt(5), np.sqrt(2), 1, np.sqrt(2)]
    assert np.allclose(m2(B.theta), m2(np.array(th))) and np.allclose(B.r, r)


def test_bin_memb_loc_first_max_tie_and_label_zero_first():
    ws = np.array([[0, 1], [1, 1]])
    rm = np.array([[9.0, 4], [4, 4]])  # label 1 has a 3-way tie at 4: first col-major = (1,0)
    f0, f1 = bin_memb_loc(ws, rm)
    assert f0.label == 0 and f0.peak == 0 and f0.other.size == 0
    assert f1.label == 1 and f1.peak == 1  # (1,0) -> linear 1


def test_segment_fields_two_blobs():
    n = 30
    yy, xx = np.mgrid[:n, :n]
    g = lambda cy, cx: np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 18.0)
    pos = np.full((n, n), 0.1)
    pos[:, :3] = 0  # unvisited strip
    spk = (g(8, 8) + g(20, 22)) * pos * 5
    seg = segment_fields(pos, spk, 3.0)
    labels = [f.label for f in seg.fields]
    assert 0 not in labels and len(seg.fields) >= 2
    assert (seg.ws_al > 0).all()  # ridges re-allocated
    assert seg.static_bin.size == 3 * n and seg.static_bin[0] == 0 and seg.static_bin[1] == 1
    # every bin belongs to exactly one field
    assert sum(f.n_other + 1 for f in seg.fields) == n * n
