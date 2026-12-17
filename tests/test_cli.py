import json

import numpy as np
import pytest
from PIL import Image

import platecorners.cli as cli
from scene import plate_quad, scene

Q = plate_quad(150, 100, 100, 30)


class FakeNet:
    """Stands in for the ONNX model: finds whatever it was told to find."""
    found = [(0.9, Q)]

    def __init__(self, *a, **k):
        pass

    def __call__(self, rgb, size=None, threshold=None):
        return [(s, q) for s, q in FakeNet.found if s >= (0.3 if threshold is None else threshold)]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OnnxPlates", FakeNet)
    photo = tmp_path / "p.jpg"
    Image.fromarray(scene(300, 200, [Q])).save(photo, quality=98)
    (tmp_path / "m.onnx").write_bytes(b"x")
    FakeNet.found = [(0.9, Q)]
    return tmp_path, photo


def run(tmp, photo, *extra):
    return cli.main(["blur", str(photo), "--model", str(tmp / "m.onnx"), "--out", str(tmp / "o.jpg"), "--corners", str(tmp / "c.json"), *extra])


def test_blurs_and_writes_the_corners(setup, capsys):
    tmp, photo = setup
    assert run(tmp, photo) == 0
    data = json.loads((tmp / "c.json").read_text())
    assert data["corner_order"] == ["top-left", "top-right", "bottom-right", "bottom-left"]
    assert len(data["plates"]) == 1 and len(data["plates"][0]["corners"]) == 4 and data["width"] == 300 and data["height"] == 200
    assert np.allclose(data["plates"][0]["corners"], Q, atol=0.1)
    before, after = np.asarray(Image.open(photo)), np.asarray(Image.open(tmp / "o.jpg"))
    assert np.abs(before[:20].astype(int) - after[:20]).max() < 12                  # far from the plate: only JPEG noise
    assert after[100, 100:200].std() < 0.4 * before[100, 100:200].std()               # the plate is smeared
    assert "1 plate found" in capsys.readouterr().out


def test_no_plate_leaves_the_photo_and_says_so(setup, capsys):
    tmp, photo = setup
    FakeNet.found = []
    assert run(tmp, photo) == 0
    assert "unchanged" in capsys.readouterr().err
    assert json.loads((tmp / "c.json").read_text())["plates"] == []


def test_fail_if_none_writes_nothing(setup):
    tmp, photo = setup
    FakeNet.found = []
    assert run(tmp, photo, "--fail-if-none") == 3 and not (tmp / "o.jpg").exists()


def test_threshold_is_passed_on(setup):
    tmp, photo = setup
    assert run(tmp, photo, "--threshold", "0.95", "--fail-if-none") == 3


def test_bad_command_lines(setup):
    tmp, photo = setup
    assert cli.main(["blur"]) == 2
    assert run(tmp, photo, "--threshold", "0") == 2
    assert run(tmp, photo, "--size", "10") == 2
    assert run(tmp, photo, "--grow", "-1") == 2
    assert cli.main(["blur", str(photo), "--model", str(tmp / "none.onnx"), "--out", str(tmp / "o.jpg")]) == 2
    (tmp / "bad.jpg").write_bytes(b"not a picture")
    assert cli.main(["blur", str(tmp / "bad.jpg"), "--model", str(tmp / "m.onnx"), "--out", str(tmp / "o.jpg")]) == 2


def test_a_photo_stored_on_its_side_is_turned_first(setup):
    tmp, _ = setup
    im = Image.fromarray(scene(300, 200))
    ex = im.getexif()
    ex[0x0112] = 6                                                             # rotate 90 clockwise on display
    im.save(tmp / "side.jpg", exif=ex)
    assert cli.main(["find", str(tmp / "side.jpg"), "--model", str(tmp / "m.onnx"), "--corners", str(tmp / "c.json")]) == 0
    data = json.loads((tmp / "c.json").read_text())
    assert (data["width"], data["height"]) == (200, 300)


def test_find_does_not_write_a_picture(setup):
    tmp, photo = setup
    assert cli.main(["find", str(photo), "--model", str(tmp / "m.onnx"), "--corners", str(tmp / "c.json")]) == 0
    assert not (tmp / "o.jpg").exists()


def test_growth_reaches_past_the_plate(setup):
    tmp, photo = setup
    assert run(tmp, photo, "--grow", "0") == 0
    tight = np.asarray(Image.open(tmp / "o.jpg")).astype(int)
    assert run(tmp, photo, "--grow", "0.6") == 0
    wide = np.asarray(Image.open(tmp / "o.jpg")).astype(int)
    assert np.abs(tight - wide)[118:130, 120:180].max() > 10                      # below the plate, inside the growth
    assert (tight[:60] == wide[:60]).all()
    assert json.loads((tmp / "c.json").read_text())["grow_fraction_of_plate_height"] == 0.6
