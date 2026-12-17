import numpy as np

from platecorners.geometry import width
from platecorners.synth import Source, array_loader, compose, make_targets
from scene import plate_quad, scene


def make_sources(n=4):
    out = []
    for i in range(n):
        q = plate_quad(300 + 20 * i, 200, 180, 50, angle=5 * i - 8)
        out.append(Source(array_loader(scene(640, 400, [q], seed=i)), q))
    return out


BGS = [scene(400, 300, seed=50), scene(400, 300, seed=51)]


def one(seed, n_plates=2, n_free=1, widths=(30, 90), **kw):
    return compose(np.random.default_rng(seed), (640, 384), make_sources(), BGS, n_plates, n_free, widths, **kw)


def test_same_seed_same_picture():
    a, qa, ua = one(3)
    b, qb, ub = one(3)
    assert (a == b).all() and ua == ub and all((x == y).all() for x, y in zip(qa, qb))
    assert not (one(4)[0] == a).all()


def test_no_plates_asked_none_given():
    img, quads, used = one(1, n_plates=0, n_free=2)
    assert quads == [] and used == [] and img.shape == (384, 640, 3)


def test_plates_are_whole_inside_the_canvas_and_at_the_asked_width():
    widths = []
    for seed in range(30):
        img, quads, used = one(seed, n_plates=3, n_free=0, widths=(30, 90))
        assert len(quads) == len(used) <= 3
        for q in quads:
            assert q[:, 0].min() >= 0 and q[:, 1].min() >= 0 and q[:, 0].max() < 640 and q[:, 1].max() < 384
            widths.append(width(q))
    assert 28 <= min(widths) and max(widths) <= 95 and len(widths) > 60


def test_the_quad_sits_on_the_pasted_plate():
    # the plates are bright and the background is dark, so the pixels inside the returned quad must be bright
    import cv2
    for seed in range(10):
        img, quads, _ = one(seed, n_plates=2, n_free=0, widths=(60, 120))
        for q in quads:
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
            inner = img[m.astype(bool)].mean()
            assert inner > 125, inner


def test_pasted_pieces_do_not_overlap_plates():
    for seed in range(20):
        _, quads, _ = one(seed, n_plates=4, n_free=2, widths=(40, 100))
        boxes = [(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()) for q in quads]
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])


def test_targets_mark_the_centres_and_nothing_else():
    img, quads, _ = one(2, n_plates=2, n_free=0)
    heat, off, weight = make_targets(quads, img.shape[:2])
    assert heat.shape == (1, 96, 160) and off.shape == (8, 96, 160)
    assert (heat == 1).sum() == len(quads)
    assert (weight > 0).sum() <= 9 * len(quads) and heat.max() <= 1 and heat.min() >= 0
    assert make_targets([], img.shape[:2])[0].max() == 0


def test_augmentation_keeps_the_quads_right():
    import cv2
    for seed in range(10):
        img, quads, _ = one(seed, n_plates=2, n_free=0, widths=(60, 120), augment=True)
        for q in quads:
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
            assert img[m.astype(bool)].mean() > 115
