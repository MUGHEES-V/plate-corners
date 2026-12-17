import numpy as np
import pytest

from platecorners.decode import STRIDE, decode, tidy
from platecorners.geometry import order_corners, quad_iou
from platecorners.synth import make_targets
from scene import plate_quad

SHAPE = (192, 320)


def roundtrip(quads, threshold=0.3):
    heat, off, weight = make_targets(quads, SHAPE)
    return decode(heat[0], off, threshold)


def test_targets_decode_to_the_same_quads():
    quads = [plate_quad(80, 60, 70, 20, 10), plate_quad(230, 120, 40, 12, -8), plate_quad(150, 150, 14, 5)]
    got = roundtrip(quads)
    assert len(got) == 3
    for q in quads:
        best = max(got, key=lambda g: quad_iou(g[1], q))[1]
        assert np.abs(best - q).max() < 0.05           # exact up to the stored precision


def test_corner_order_survives():
    q = plate_quad(100, 90, 80, 24, angle=12)
    (score, got), = roundtrip([q])
    assert np.allclose(got, q, atol=0.05)
    assert np.allclose(tidy([(score, got)])[0][1], q, atol=0.05)
    assert got[0, 0] < got[1, 0] and got[0, 1] < got[3, 1]


def test_no_plate_gives_nothing():
    assert roundtrip([]) == []


def test_two_plates_next_to_each_other_stay_two():
    a, b = plate_quad(70, 80, 60, 18), plate_quad(150, 80, 60, 18)
    assert len(roundtrip([a, b])) == 2


def test_threshold_and_duplicates():
    heat = np.zeros((48, 80), np.float32)
    off = np.zeros((8, 48, 80), np.float32)
    q, other = plate_quad(100, 80, 60, 20), plate_quad(285, 165, 60, 20)
    for (y, x, v, quad) in ((20, 25, 0.9, q), (20, 26, 0.85, q), (41, 71, 0.2, other)):   # two peaks on one plate, a weak plate
        centre = np.array([(x + 0.5) * STRIDE, (y + 0.5) * STRIDE])
        off[:, y, x] = ((quad - centre) / 64).reshape(8)
        heat[y, x] = v
    assert len(decode(heat, off, 0.1)) == 2           # the duplicate on the same plate is dropped
    assert len(decode(heat, off, 0.5)) == 1
    assert [round(s, 2) for s, _ in decode(heat, off, 0.1)] == [0.9, 0.2]


def test_maps_that_do_not_fit_are_refused():
    with pytest.raises(ValueError):
        decode(np.zeros((4, 4), np.float32), np.zeros((8, 5, 4), np.float32))
    with pytest.raises(ValueError):
        decode(np.zeros((4, 4), np.float32), np.zeros((6, 4, 4), np.float32))


def test_tidy_puts_twisted_corners_back_and_clips():
    q = plate_quad(100, 90, 80, 24)
    twisted = q[[2, 3, 0, 1]]
    out = tidy([(0.9, twisted)])[0][1]
    assert np.allclose(out, order_corners(q))
    far = q + [1000, -1000]
    clipped = tidy([(0.9, far)], (100, 200))[0][1]
    assert clipped[:, 0].max() <= 199 and clipped[:, 1].min() >= 0
