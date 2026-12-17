import numpy as np
import pytest

from platecorners.geometry import bbox
from platecorners.score import corner_error, match, photo_record, ratio_ci
from scene import plate_quad

A, B = plate_quad(60, 50, 60, 20), plate_quad(200, 50, 60, 20)
SHAPE = (120, 300)


def test_match_is_one_to_one_strongest_first():
    preds = [(0.6, A + [2, 0]), (0.9, A)]                  # two predictions on one plate
    flags, which, ious = match(preds, [A, B])
    assert flags == [False, True] and which == [-1, 0] and ious[1] == pytest.approx(1.0)


def test_match_needs_enough_overlap():
    assert match([(0.9, A + [25, 0])], [A])[0] == [False]                 # too far
    assert match([(0.9, A + [4, 0])], [A])[0] == [True]


def test_match_with_boxes_uses_the_bounding_box():
    tilted = plate_quad(60, 50, 60, 20, angle=20)
    box = bbox(tilted)
    assert match([(0.9, tilted)], [box], as_box=True)[0] == [True]
    assert match([(0.9, tilted + [60, 0])], [box], as_box=True)[0] == [False]


def test_record_counts_found_missed_and_extra():
    rec = photo_record([(0.9, A), (0.8, A + [100, 40]), (0.1, B)], [A, B], SHAPE, 0.3, [0.0])
    assert rec["n_truth"] == 2 and rec["n_pred"] == 2 and rec["tp"] == 1 and rec["found"] == [True, False]
    assert rec["coverage"][0.0] == [True, False]                             # the missed plate is not covered


def test_record_ignores_predictions_under_the_threshold():
    rec = photo_record([(0.2, A)], [A], SHAPE, 0.3, [0.0])
    assert rec["n_pred"] == 0 and rec["found"] == [False]


def test_coverage_rises_with_growth_and_costs_more_area():
    pred = [(0.9, A + [3, 1])]
    rec = photo_record(pred, [A], SHAPE, 0.3, [0.0, 0.2])
    assert rec["coverage"][0.0] == [False] and rec["coverage"][0.2] == [True]
    assert rec["blur_area_quad"][0.2] > rec["blur_area_quad"][0.0] > 0
    assert rec["blur_area_box"][0.2] >= rec["blur_area_quad"][0.2]


def test_a_tilted_plate_costs_the_box_more():
    t = plate_quad(150, 60, 100, 25, angle=25)
    rec = photo_record([(0.9, t)], [t], SHAPE, 0.3, [0.1])
    assert rec["blur_area_box"][0.1] > 1.2 * rec["blur_area_quad"][0.1]
    assert rec["coverage"][0.1] == [True] and rec["coverage_box"][0.1] == [True]


def test_corner_error_is_a_fraction_of_the_width():
    assert corner_error(A + [3, 0], A) == pytest.approx(3 / 60)


def test_interval_is_narrow_for_many_pictures_and_wide_for_few():
    rng = np.random.default_rng(0)
    big = rng.integers(0, 2, 2000).astype(float)
    small = big[:20]
    _, lo_b, hi_b = ratio_ci(big, np.ones_like(big))
    _, lo_s, hi_s = ratio_ci(small, np.ones_like(small))
    assert 0.040 < hi_b - lo_b < 0.050 and hi_s - lo_s > 0.3


def test_interval_holds_the_point_and_the_paired_difference():
    num = np.array([1.0, 1, 1, 0, 1, 1, 0, 1, 1, 1] * 10)
    den = np.ones_like(num)
    (p, lo, hi), (d, dlo, dhi) = ratio_ci(num, den, num2=num * 0, den2=den)
    assert lo[0] <= p[0] <= hi[0] and d[0] == pytest.approx(p[0]) and dlo[0] > 0.5
    only = ratio_ci(np.ones(5), np.ones(5))
    assert only[1][0] == only[2][0] == 1.0
