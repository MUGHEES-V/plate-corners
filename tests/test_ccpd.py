import numpy as np
import pytest

from platecorners.ccpd import parse_name

NAME = "0-0_0-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16_37-63-89.jpg"


def test_corners_are_put_in_the_fixed_order():
    quad, key = parse_name(NAME)
    # the name lists bottom-right, bottom-left, top-left, top-right
    assert np.allclose(quad, [[154, 383], [363, 402], [386, 473], [177, 454]])
    assert key == (0, 0, 22, 27, 27, 33, 16, 37)


def test_a_folder_in_front_of_the_name_is_ignored():
    assert np.allclose(parse_name("a/b\\" + NAME)[0], parse_name(NAME)[0])


def test_other_names_are_refused():
    for bad in ("photo.jpg", NAME.rsplit("-", 1)[0] + ".jpg", "0-0_0-1&1_2&2-1&1_2&2_3&3-0_0-63-89.jpg", NAME.replace("386&473_177&454_154&383_363&402", "1&1_2&2_3&3")):
        with pytest.raises(ValueError):
            parse_name(bad)
