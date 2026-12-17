import cv2
import numpy as np

from platecorners.blur import blur_plates
from scene import plate_quad, scene

Q = plate_quad(150, 100, 120, 36, angle=8)


def sharpness(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.abs(cv2.Laplacian(g, cv2.CV_32F))[mask].mean())


def test_only_the_mask_changes_and_it_gets_blurry():
    img = scene(300, 200, [Q])
    out, mask = blur_plates(img, [Q], 0.1)
    assert (out[~mask] == img[~mask]).all()
    assert mask.sum() > 0 and sharpness(out, mask) < 0.25 * sharpness(img, mask)


def test_the_plate_is_inside_the_blur():
    from platecorners.geometry import covered
    img = scene(300, 200, [Q])
    _, mask = blur_plates(img, [Q], 0.05)
    assert covered(Q, mask)


def test_box_blurs_more_than_the_quad():
    img = scene(300, 200, [Q])
    assert blur_plates(img, [Q], 0.1, as_box=True)[1].sum() > blur_plates(img, [Q], 0.1)[1].sum()


def test_nothing_found_nothing_changed():
    img = scene(300, 200)
    out, mask = blur_plates(img, [], 0.1)
    assert (out == img).all() and not mask.any()


def test_two_plates_and_one_at_the_edge():
    img = scene(300, 200, [Q])
    edge = np.array([[-20, 150], [60, 150], [60, 180], [-20, 180]], float)
    out, mask = blur_plates(img, [Q, edge], 0.1)
    assert mask[160, 0] and mask[100, 150] and out.shape == img.shape
