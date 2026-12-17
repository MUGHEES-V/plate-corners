import numpy as np

from platecorners.infer import MULTIPLE, OnnxPlates, letterbox
from platecorners.synth import make_targets
from scene import plate_quad


class FakeSession:
    """Answers with the maps a perfect network would give for one plate, in the coordinates of the padded input."""

    def __init__(self, quad_in_photo, scale):
        self.q, self.scale, self.seen = quad_in_photo, scale, None

    def run(self, _, feed):
        x = feed["image"]
        self.seen = x.shape
        heat, off, _ = make_targets([self.q * self.scale], (x.shape[2], x.shape[3]))
        return heat[None], off[None]


def detector(session, size):
    d = object.__new__(OnnxPlates)
    d.session, d.size = session, size
    return d


def test_quads_come_back_in_the_photos_own_pixels():
    rgb = np.zeros((600, 1000, 3), np.uint8)               # not square, bigger than the network size
    q = plate_quad(700, 320, 150, 45, angle=6)
    for size in (320, 800):
        scale = size / 1000
        s = FakeSession(q, scale)
        (score, got), = detector(s, size)(rgb, size, 0.3)
        assert np.abs(got - q).max() < 0.3 / scale + 0.1 and score == 1.0
        assert s.seen[2] % MULTIPLE == 0 and s.seen[3] % MULTIPLE == 0


def test_a_small_photo_is_scaled_up():
    rgb = np.zeros((100, 200, 3), np.uint8)
    q = plate_quad(120, 50, 40, 12)
    s = FakeSession(q, 3.2)
    (score, got), = detector(s, 640)(rgb, 640, 0.3)
    assert np.abs(got - q).max() < 0.2


def test_the_default_size_and_threshold_come_from_the_frozen_file():
    rgb = np.zeros((100, 200, 3), np.uint8)
    q = plate_quad(120, 50, 40, 12)
    from platecorners.infer import frozen
    size = frozen()["size"]
    s = FakeSession(q, size / 200)
    assert len(detector(s, size)(rgb)) == 1
    assert s.seen[3] == -(-size // 32) * 32
