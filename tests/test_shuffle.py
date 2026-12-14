import numpy as np
import pytest

from fieldshuffle.fields import Field, bin_memb_loc, segment_fields
from fieldshuffle.shuffle import (
    FieldShuffleError,
    ShuffleDraws,
    apply_shuffle,
    draw_shuffle,
    shuf_fields,
    shuf_fields_arrays,
    ShufflePlan,
    shuf_fields_batch,
    shuf_fields_reference,
)
from test_fields import hand_field_setup


def test_shuf_fields_reference_hand_derived():
    """4x4 map, two fields (A = columns 0-1 with peak (1,1)=lin 5, B = columns 2-3 with peak
    (2,2)=lin 10), no static bins.  Linear index = i + 4*j (0-based, column-major).

    DRAWS
      field_perm = [1, 0]   -> new[p[i]] = old[i]: A goes to slot 1, B to slot 0 => processing
                               order is [B, A]
      centre_perm = [4, 11, 0, 1, 2, 3, 5, ...]  -> centres: B -> lin 4 = (0,1); A -> lin 11 = (3,2)
      orient1 = [pi, 0]  (B, A)      orient2 = [0, pi/2]  (B, A)
    shufInds[4] = peak B = 10 ; shufInds[11] = peak A = 5.

    STEP 1 - order of each field's own bins by (r, theta+orient1), theta = atan2(-dI, dJ):
      A (orient 0):  r=1: 4 (pi/2), 1 (pi), 6 (3pi/2);  r=sqrt2: 0 (3pi/4), 2 (5pi/4);
                     r=2: 7;  r=sqrt5: 3          -> [4, 1, 6, 0, 2, 7, 3]
      B (orient pi): r=1: 11 (pi/2), 14 (pi), 9 (3pi/2); r=sqrt2: 15 (3pi/4), 13 (5pi/4);
                     r=2: 8; r=sqrt5: 12          -> [11, 14, 9, 15, 13, 8, 12]
    STEP 2 - order of all bins around each new centre by (r, theta+orient2) with
      theta = atan2(dI, dJ) (NO minus: reflection quirk), centres 4 and 11 blanked:
      B centre (0,1), orient 0:
        r=1: 8 (0), 5 (pi/2), 0 (pi); r=sqrt2: 9 (pi/4), 1 (3pi/4); r=2: 12 (0), 6 (pi/2);
        r=sqrt5: 13 (.46), 10 (1.11), 2 (2.03); r=sqrt8: 14; r=3: 7; r=sqrt10: 3; r=sqrt13: 15
        -> [8, 5, 0, 9, 1, 12, 6, 13, 10, 2, 14, 7, 3, 15]
      A centre (3,2), orient pi/2:
        r=1: 10 (0), 15 (pi/2), 7 (3pi/2); r=sqrt2: 14 (pi/4), 6 (7pi/4); r=2: 9 (0), 3 (3pi/2);
        r=sqrt5: 13 (.46), 2 (5.18), 5 (5.82); r=sqrt8: 1; r=3: 8; r=sqrt10: 12 (.32), [4 blank];
        r=sqrt13: 0       -> [10, 15, 7, 14, 6, 9, 3, 13, 2, 5, 1, 8, 12, 0]
    STEP 3 - round robin = column-major read of rows B=[11,14,9,15,13,8,12], A=[4,1,6,0,2,7,3]:
      11(B) 4(A) 14(B) 1(A) 9(B) 6(A) 15(B) 0(A) 13(B) 2(A) 8(B) 7(A) 12(B) 3(A)
      each goes to the first still-free bin of its field's list:
      11->8, 4->10, 14->5, 1->15, 9->0, 6->7, 15->9, 0->14, 13->1, 2->6, 8->12, 7->3, 12->13, 3->2
    RESULT  target:  0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
            source:  9 13  3  7 10 14  2  6 11 15  4  5  8 12  0  1
    """
    ws, rm = hand_field_setup()
    fields = bin_memb_loc(ws, rm)
    cp = [4, 11] + [k for k in range(16) if k not in (4, 11)]
    draws = ShuffleDraws(
        np.array([1, 0]), np.array(cp), np.array([np.pi, 0.0]), np.array([0.0, np.pi / 2])
    )
    expected = [9, 13, 3, 7, 10, 14, 2, 6, 11, 15, 4, 5, 8, 12, 0, 1]
    ref = shuf_fields_reference((4, 4), fields, np.array([], dtype=int), draws)
    assert ref.tolist() == expected
    assert shuf_fields_arrays((4, 4), fields, np.array([], dtype=int), draws).tolist() == expected
    assert sorted(ref.tolist()) == list(range(16))


def test_shuf_fields_reference_static_bins_fixed():
    ws, rm = hand_field_setup()
    fields = bin_memb_loc(ws, rm)
    static = np.array([0, 7, 12])
    rng = np.random.default_rng(1)
    for _ in range(20):
        d = draw_shuffle(rng, 2, 16 - 3)
        s = shuf_fields_reference((4, 4), fields, static, d)
        assert (s[static] == static).all()
        assert sorted(s.tolist()) == list(range(16))


def test_empty_fields_identity_and_errors():
    s = shuf_fields_reference((3, 3), [], np.array([], dtype=int), ShuffleDraws(np.array([]), np.arange(9), np.array([]), np.array([])))
    assert s.tolist() == list(range(9))
    # peak that is a static bin: MATLAB runs out of free bins -> error
    ws = np.array([[1, 1], [2, 2]])
    rm = np.array([[1.0, 0], [2, 0]])
    fields = bin_memb_loc(ws, rm)
    d = ShuffleDraws(np.array([0, 1]), np.arange(3), np.zeros(2), np.zeros(2))
    with pytest.raises(FieldShuffleError):
        shuf_fields_reference((2, 2), fields, np.array([0]), d)
    with pytest.raises(FieldShuffleError):
        shuf_fields_arrays((2, 2), fields, np.array([0]), d)
    # more fields than movable bins
    with pytest.raises(FieldShuffleError):
        shuf_fields_reference((2, 2), fields, np.array([0, 1, 2]), d)


def random_case(rng):
    ny, nx = rng.integers(6, 22, size=2)
    yy, xx = np.mgrid[:ny, :nx]
    nblob = int(rng.integers(0, 6))
    rm = np.zeros((ny, nx))
    for _ in range(nblob):
        cy, cx, s = rng.random() * ny, rng.random() * nx, 1 + rng.random() * 3
        rm += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s**2)) * (1 + rng.random())
    pos = rng.integers(1, 5, size=(ny, nx)).astype(float)
    mode = rng.integers(0, 3)
    if mode >= 1:  # unvisited regions incl. walls
        pos[rng.random((ny, nx)) < 0.15] = 0
        if mode == 2:
            pos[:, : int(rng.integers(0, 3))] = 0
    spk = np.floor(rm * pos * 3)
    return pos, spk


def test_fast_equals_reference_random_cases():
    rng = np.random.default_rng(2024)
    n_checked = 0
    attempts = 0
    while n_checked < 250 and attempts < 600:
        attempts += 1
        pos, spk = random_case(rng)
        seg = segment_fields(pos, spk, 3.0)
        n_mov = pos.size - seg.static_bin.size
        if len(seg.fields) > n_mov or len(seg.fields) == 0:
            continue
        d = draw_shuffle(rng, len(seg.fields), n_mov)
        try:
            ref = shuf_fields_reference(seg.shape, seg.fields, seg.static_bin, d)
        except FieldShuffleError:
            with pytest.raises(FieldShuffleError):
                shuf_fields(seg, draws=d)
            n_checked += 1
            continue
        fast = shuf_fields(seg, draws=d)
        assert np.array_equal(ref, fast)
        n_checked += 1
    assert n_checked >= 250


def test_fix_reflection_flag_changes_result_but_is_a_permutation():
    ws, rm = hand_field_setup()
    fields = bin_memb_loc(ws, rm)
    rng = np.random.default_rng(3)
    n_diff = 0
    for _ in range(20):
        d = draw_shuffle(rng, 2, 16)
        a = shuf_fields_reference((4, 4), fields, np.array([], dtype=int), d)
        b = shuf_fields_reference((4, 4), fields, np.array([], dtype=int), d, fix_reflection=True)
        assert sorted(b.tolist()) == list(range(16))
        n_diff += not np.array_equal(a, b)
    assert n_diff > 0


def test_batch_and_apply_shuffle():
    pos, spk = random_case(np.random.default_rng(8))
    pos[0, 0] = 0
    pos[1:, 0] = 1
    seg = segment_fields(pos, spk, 3.0)
    out = shuf_fields_batch(seg, 5, 4)
    assert out.shape == (4, pos.size)
    for row in out:
        sp = apply_shuffle(spk, row)
        assert sp.sum() == spk.sum() and np.array_equal(np.sort(sp.ravel()), np.sort(spk.ravel()))
    assert np.array_equal(out, shuf_fields_batch(seg, 5, 4))  # deterministic for a seed


def test_shuf_fields_reference_hand_derived_with_static_bins():
    """Independent oracle (derived by hand, NOT using _prepare/_member_orders/_placement_order).

    Same 4x4 map/fields as the first hand test, but bins 0 (in A), 12 and 15 (in B) are
    unvisited/static.  bin2mv = [1..11, 13, 14] (13 bins).  Draws: field_perm=[1,0] (order B, A);
    centre_perm=[3, 10, ...] -> centres bin2mv[3]=4 (B) and bin2mv[10]=11 (A); orient1=[pi,0];
    orient2=[0,pi/2].  shuf[4]=10, shuf[11]=5, shuf[0,12,15]=0,12,15.
    Own-bin orders (earlier derivation, static removed): B=[11,14,9,13,8]  A=[4,1,6,2,7,3]
    Placement lists (centres 4,11 and static 0,12,15 blanked):
      B: [8,5,9,1,6,13,10,2,14,7,3]    A: [10,7,14,6,9,3,13,2,5,1,8]
    Round robin (column-major of rows B, A): 11B 4A 14B 1A 9B 6A 13B 2A 8B 7A 3A
      11->8, 4->10, 14->5, 1->7, 9->9, 6->14, 13->1, 2->6, 8->13, 7->3, 3->2
    """
    ws, rm = hand_field_setup()
    fields = bin_memb_loc(ws, rm)
    static = np.array([0, 12, 15])
    centre_perm = np.array([3, 10, 0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 12])
    d = ShuffleDraws(np.array([1, 0]), centre_perm, np.array([np.pi, 0.0]), np.array([0.0, np.pi / 2]))
    expected = [0, 13, 3, 7, 10, 14, 2, 1, 11, 9, 4, 5, 12, 8, 6, 15]
    assert shuf_fields_reference((4, 4), fields, static, d).tolist() == expected
    assert shuf_fields_arrays((4, 4), fields, static, d).tolist() == expected
    assert ShufflePlan((4, 4), fields, static).shuffle(d).tolist() == expected
