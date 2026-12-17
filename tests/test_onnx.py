import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")

from platecorners.decode import STRIDE
from platecorners.export import export
from platecorners.infer import OnnxPlates, letterbox
from platecorners.net import PlateNet, focal_loss, offset_loss
from platecorners.synth import make_targets
from scene import plate_quad, scene


def test_letterbox_scales_the_long_side_and_pads_to_32():
    x, scale = letterbox(np.zeros((90, 200, 3), np.uint8), 100)
    assert scale == 0.5 and x.shape == (1, 3, 64, 128) and x.dtype == np.float32
    assert x[0, :, 50:, :].min() == 0.5 and x[0, :, :45, :100].max() == 0.0     # grey padding, picture untouched


def test_the_network_takes_two_sizes_and_gives_quarter_size_maps():
    net = PlateNet(width=8).eval()
    for h, w in ((96, 128), (160, 224)):
        heat, off = net(torch.rand(1, 3, h, w))
        assert heat.shape == (1, 1, h // STRIDE, w // STRIDE) and off.shape == (1, 8, h // STRIDE, w // STRIDE)
        assert 0 <= heat.min() and heat.max() <= 1


def test_a_few_steps_on_one_drawn_picture_lower_the_loss_and_find_the_plate():
    torch.manual_seed(0)
    q = plate_quad(96, 64, 56, 18)
    img = scene(192, 128, [q])
    heat, off, weight = make_targets([q], img.shape[:2])
    x = torch.from_numpy(img.transpose(2, 0, 1)[None].astype(np.float32) / 255)
    h, o, w = (torch.from_numpy(a)[None] for a in (heat, off, weight))
    net = PlateNet(width=16)
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    losses = []
    for _ in range(60):
        ph, po = net(x, raw=True)
        loss = focal_loss(ph, h) + offset_loss(po, o, w)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.4 * losses[0]
    net.eval()
    from platecorners.decode import decode
    ph, po = net(x)
    found = decode(ph[0, 0].detach().numpy(), po[0].detach().numpy(), 0.3)
    assert len(found) == 1 and np.abs(found[0][1] - q).max() < 6


def test_loss_ignores_cells_without_weight():
    p, t = torch.zeros(1, 8, 4, 4), torch.ones(1, 8, 4, 4)
    assert offset_loss(p, t, torch.zeros(1, 4, 4)) == 0


def test_onnx_file_agrees_with_torch_at_two_sizes(tmp_path):
    net = PlateNet(width=8).eval()
    path = tmp_path / "m.onnx"
    export(net, path)
    det = OnnxPlates(path, size=128)
    for shape, size in (((100, 150, 3), 128), ((240, 180, 3), 192)):
        rgb = np.random.default_rng(1).integers(0, 255, shape, np.uint8)
        heat, off, scale = det.maps(rgb, size)
        x, s2 = letterbox(rgb, size)
        with torch.no_grad():
            th, to = net(torch.from_numpy(x))
        assert scale == s2 and np.abs(heat - th[0, 0].numpy()).max() < 1e-4 and np.abs(off - to[0].numpy()).max() < 1e-3


def test_cells_next_to_a_plate_centre_are_punished_lightly():
    target = torch.zeros(1, 1, 9, 9)
    target[0, 0, 4, 4] = 1.0
    target[0, 0, 4, 5] = 0.6
    low = torch.full((1, 1, 9, 9), -6.0)
    a = low.clone(); a[0, 0, 4, 4] = 2.2
    b = a.clone(); b[0, 0, 4, 5] = 1.4                      # a confident neighbour: sigmoid 0.8 where the target is 0.6
    assert focal_loss(b, target) < 0.1
    c = a.clone(); c[0, 0, 0, 0] = 1.4                       # the same confidence far from the plate is a mistake
    assert focal_loss(c, target) > 0.5
