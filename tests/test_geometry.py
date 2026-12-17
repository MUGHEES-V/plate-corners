import itertools

import numpy as np
import pytest

from platecorners.geometry import (area, box_iou, bbox, box_quad, covered, height, order_corners, quad_iou, region, width)
from scene import plate_quad

RECT = np.array([[10, 20], [110, 20], [110, 50], [10, 50]], float)


def test_order_is_fixed_for_every_listing_of_the_corners():
    for perm in itertools.permutations(range(4)):
        assert np.allclose(order_corners(RECT[list(perm)]), RECT)


@pytest.mark.parametrize("angle", [-30, -15, -5, 0, 5, 15, 30])
def test_order_of_a_tilted_plate(angle):
    # a long plate tilted by 15 degrees has one end lower than the other end's bottom edge: sorting by height alone fails
    q = plate_quad(100, 100, 80, 20, angle=angle)
    for perm in itertools.permutations(range(4)):
        assert np.allclose(order_corners(q[list(perm)]), q)


def test_size_measures():
    assert area(RECT) == 3000 and width(RECT) == 100 and height(RECT) == 30
    assert bbox(RECT) == (10, 20, 110, 50)
    trapezoid = np.array([[0, 0], [100, 0], [80, 40], [20, 20]], float)           # top edge 100, bottom edge about 63
    assert width(trapezoid) == pytest.approx((100 + np.hypot(60, 20)) / 2) and height(trapezoid) == pytest.approx((np.hypot(20, 20) + np.hypot(20, 40)) / 2)


def test_iou():
    assert quad_iou(RECT, RECT) == pytest.approx(1.0)
    assert quad_iou(RECT, RECT + [500, 0]) == 0.0
    half = RECT + [50, 0]                               # half of the width overlaps: 50*30 / (3000 + 3000 - 1500)
    assert quad_iou(RECT, half) == pytest.approx(1500 / 4500)
    assert quad_iou(RECT, np.zeros((4, 2))) == 0.0      # a degenerate quad overlaps nothing


def test_region_grows_with_the_fraction_of_height():
    shape = (200, 300)
    sizes = [region([RECT], shape, f).sum() for f in (0.0, 0.1, 0.3)]
    assert sizes[0] < sizes[1] < sizes[2]
    assert sizes[0] == pytest.approx(3000, rel=0.08)
    big = RECT * 2
    small_growth = region([RECT], shape, 0.2).sum() - region([RECT], shape, 0).sum()
    # twice the height, so twice the margin: the added area is about four times as large
    shape2 = (400, 600)
    big_growth = region([big], shape2, 0.2).sum() - region([big], shape2, 0).sum()
    assert 3.2 < big_growth / small_growth < 4.8


def test_region_box_contains_the_quad():
    q = plate_quad(100, 80, 100, 30, angle=20)
    shape = (200, 300)
    for f in (0.0, 0.1):
        a, b = region([q], shape, f), region([q], shape, f, as_box=True)
        assert (a & ~b).sum() == 0 and b.sum() > a.sum()


def test_region_with_no_quads_and_at_the_photo_edge():
    assert not region([], (50, 60), 0.2).any()
    edge = np.array([[-10, -5], [30, -5], [30, 10], [-10, 10]], float)
    m = region([edge], (50, 60), 0.2)
    assert m[0, 0] and m.shape == (50, 60)


def test_covered_needs_every_pixel():
    shape = (200, 300)
    truth = RECT
    assert covered(truth, region([truth], shape, 0.0))
    shifted = RECT + [3, 0]
    assert not covered(truth, region([shifted], shape, 0.0))
    assert covered(truth, region([shifted], shape, 0.15))
    assert not covered(truth, region([], shape, 0.5))


def test_box_of_a_tilted_quad_blurs_more():
    q = plate_quad(100, 80, 100, 30, angle=25)
    shape = (200, 300)
    assert region([q], shape, 0.1, as_box=True).sum() > 1.2 * region([q], shape, 0.1).sum()
    assert box_quad(bbox(q)).shape == (4, 2)


def test_box_iou():
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
