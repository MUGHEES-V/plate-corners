# plate-corners

Find every car number plate in a photo as four corner points, so the whole plate can be blurred.

![A white mini car seen from behind in a car park, with its green plate blurred and outlined in green](media/working_rear.jpg)

The model finds one plate or several, or none, and gives each as four corners in a fixed order (top left, top right,
bottom right, bottom left, as the plate is read). It does this with a small network written in plain PyTorch and run
through ONNX Runtime on an ordinary processor, in 25 ms for a 1280 x 720 photo on my PC. **It only knows green Chinese
plates.** On held-out CCPD2020 photos it finds 96.5 per cent of them. On a different source of photos (Open Images) with
plates of other countries it finds none of 331 at its frozen input size, and 6 at the best other size. That limit is the
main fact about this repo.

The photo above is a Wikimedia Commons photo that no part of my data came from. The blur and the green outline are the
model's. Read it as an example, not a measurement.

## Results

All figures come from one held-out run on 17 December 2026, made after the settings were frozen. The marks were written
first, in [PROTOCOL.md](PROTOCOL.md). Six of the ten were met and four were missed. Every table below is printed by
`python tools/tables.py` from the files in `results/`, and the figures in the text come from the same files, except the
download counts under "What was run", which come from the photo manifest that `tools/fetch_oi.py` writes.

Frozen on the tuning pictures: input size 800, score threshold 0.5, and the quad grown by 0.5 of its own height before
the blur.

**The input size is the centre of it.** The same weights, run at nine input sizes on 1,200 test pictures of 1280 x 720
with 2,212 plates (0 to 4 plates each, built from CCPD2020 `test` photos on Open Images backgrounds):

![Left: recall by plate width at the input. Right: recall against input size for networks A and B](media/recall_by_size.jpg)

| Input size (long side) | Recall, all plates | Recall, plates under 24 px wide at the input | Recall, plates 24 px or wider |
|---|---|---|---|
| 320 | 72.6% (70.7 to 74.4) | 60.6% (58.2 to 63.1) | 98.3% (97.3 to 99.2) |
| 448 | 83.3% (81.8 to 84.8) | 71.6% (68.9 to 74.1) | 97.9% (96.9 to 98.7) |
| 640 | 93.9% (92.9 to 94.9) | 88.7% (86.6 to 90.7) | 98.1% (97.3 to 98.9) |
| 800 | 96.7% (96.0 to 97.4) | 94.9% (93.4 to 96.4) | 97.8% (97.0 to 98.6) |
| 1280 | 96.4% (95.6 to 97.2) | 94.6% (92.5 to 96.6) | 96.9% (96.1 to 97.7) |

(Brackets are 95% bootstrap intervals over pictures, 2,000 resamples. The full table has nine sizes.)

What the plate width at the input explains, with all sizes pooled: recall is 1.1% below 6 px, 56.6% from 6 to 8 px, 92.5% from
8 to 12 px, and 96 to 98% from 12 px upwards. A plate is lost because it is narrower than about 8 px at the input, and
not because of anything else about it. Going from 640 to 800 gives +2.8 points (2.0 to 3.7) and the small plates gain
6 points. Going on to 1280 gives nothing more: +2.5 against 640, no better than 800. So the larger input fixed most of
the loss, but only up to 800, and not by the 5 points I had set as the mark.

Growing the input is not free in the other direction. On the CCPD2020 `test` photos, which have one large plate each, 320
gives the best recall and 1280 collapses:

| Input size | Recall | Precision |
|---|---|---|
| 320 | 97.7% (97.3 to 98.0) | 99.6% (99.4 to 99.8) |
| 640 | 97.2% (96.7 to 97.6) | 99.1% (98.8 to 99.4) |
| 800 | 96.5% (96.0 to 97.0) | 97.6% (97.1 to 98.1) |
| 1280 | 61.2% (59.9 to 62.5) | 61.6% (60.2 to 63.0) |

5,006 photos. I trained plates between 8 and 240 px wide; at 1280 a CCPD plate is wider than that. My reading is that the
network has a range of plate widths it knows and fails above it. A second network trained only on plates from 6 to 60 px
(network B) shows the same thing more plainly: it is the best of the two on the smallest plates, and by input 1024 it finds
59% of the plates 24 px or wider. The size that suits one kind of photo is not the size that suits another.

**Fully covered is its own measure, and it needs growing.** "Fully covered" here means every labelled pixel of the plate
is inside the blur. 2,212 plates, found ones only, network A at 800:

| Growth (fraction of plate height) | Found plates fully covered, quad blur | Same, box blur | Photo blurred, quad | Photo blurred, box |
|---|---|---|---|---|
| 0.0 | 9.9% (8.7 to 11.2) | 22.7% (20.9 to 24.4) | 0.72% | 0.87% |
| 0.1 | 54.0% (51.9 to 56.0) | 68.5% (66.4 to 70.5) | 0.91% | 1.07% |
| 0.3 | 91.0% (89.7 to 92.2) | 94.7% (93.7 to 95.6) | 1.32% | 1.51% |
| 0.4 | 96.5% (95.7 to 97.3) | 97.7% (97.0 to 98.3) | 1.54% | 1.75% |
| 0.5 | 98.2% (97.6 to 98.7) | 98.6% (98.0 to 99.0) | 1.77% | 2.00% |

![Fully covered share against growth, quad blur and box blur](media/coverage_by_growth.jpg)

With no growth, only 9.9% of the plates found are fully covered. At 0.5 it is 98.2%, which is 88 points more for
about 1 point more of the photo blurred. The quad does not beat the box in the way I had expected. At the same growth
it blurs less of the photo, but it also covers fewer plates. At the growth the tuning rule picked for each (0.5 for the
quad, 0.4 for the box), the quad covers 98.2% for 1.77% of the photo and the box 97.7% for 1.75%: the box is a little
cheaper and covers a little less, so the quad gives no saving. The rule asks for 98% of found plates covered on the
tuning pictures.

![The same plate blurred as a quad (left) and as a box (right), each outlined in white](media/quad_versus_box.jpg)

**Does it find plates?** Network A, size 800, threshold 0.5:

| Test set | Photos | Plates | Recall | Precision |
|---|---|---|---|---|
| Composite pictures, all | 1,200 | 2,212 | 96.7% (96.0 to 97.4) | 98.7% (98.2 to 99.1) |
| Composite, plates 24 px or wider at the input | 1,200 | 1,392 | 97.8% (97.0 to 98.6) | |
| Composite, without near-twins (see below) | 593 | 708 | 97.0% (95.8 to 98.2) | 98.1% (97.1 to 99.0) |
| CCPD2020 `test` photos as they are | 5,006 | 5,006 | 96.5% (96.0 to 97.0) | 97.6% (97.1 to 98.1) |
| CCPD2020 `test`, without near-twins | 3,207 | 3,207 | 96.5% (95.9 to 97.2) | 97.5% (96.8 to 98.0) |

The median corner error on the composite pictures is 3.2% of the plate width, and 7.2% at the 90th percentile. Precision
on CCPD2020 is a lower bound: a photo can show a second plate in the background that the label does not have. On the
tuning pictures I looked at all 16 false positives and 3 of them were real plates the labels missed.

**Near-twins.** CCPD2020 has the same cars many times. The plate characters of 1,777 of the 5,006 official test photos
(35%) also appear in `train` or `val`. 44 test photos are within 0.95 DINOv2 similarity of a photo there, and 22 of those
already share a plate, so the similarity adds 22 more: 1,799 in all. A near-twin is a test photo that is either. The
cleaned figures above leave the 1,799 out, and the answer does not move: 96.7% against 97.0% on the composites, 96.5%
against 96.5% on the CCPD photos. So, for this model, the repeated cars do not inflate the result. I looked at 6 of the 20
contact sheets of pairs, all from the higher bands of similarity, and the DINOv2 similarity found pairs of the same car
model rather than the same car, so the plate characters are the main key. The details are in the protocol's second
amendment.

**A simple baseline is far behind.** A classic edge-and-contour finder with no training finds 21.1% (18.3 to 24.2) of the
plates on the first 400 composite pictures, at 2.2% precision. The network on the same pictures: 96.5% (95.1 to 97.8) at
98.1%.

**It runs fast on a processor.** ONNX Runtime on this PC (an AMD processor, default threads), 1280 x 720 photos, scaling,
network, decoding and blur: 25 ms median, 61 ms at the 90th percentile. On one thread it is 96 ms. The ONNX file (11.7 MB)
gives the same plates as PyTorch on all 40 pictures I checked, with corners within 0.0001 px.

| Mark, set before the run | Result |
|---|---|
| 1. Composite, plates 24 px or wider: recall and precision at least 0.95 | met, 97.8% and 98.7% |
| 2. CCPD2020 test: recall at least 0.98 and precision at least 0.95 | **missed**, recall 96.5%, precision 97.6% |
| 3. Found plates fully covered at least 0.95 after growth, and the quad blur cheaper than the box blur | **missed**, 98.2% covered, but the quad costs 1.77% of the photo against 1.75% for the box |
| 4. Growth adds at least 10 points of covered share | met, 9.9% to 98.2% |
| 5. Recall at 1280 at least 5 points above 640, paired interval above 0 | **missed**, +2.5 points (1.6 to 3.5) |
| 6. Pooled over sizes, recall at least 0.9 from a width of at most 32 px | met, from 8 px |
| 7. Cleaned against full recall within 0.01, composite and native | met, 0.003 and 0.000 |
| 8. Open Images: recall 0.5 for plates 24 px or wider, at most 0.10 false positives per plate-free photo | **missed**, recall 0.0%; false positives 0.025, which is fine |
| 9. 1280 x 720 photo with blur at most 1.0 s on a processor; ONNX agrees with PyTorch | met, 0.025 s |
| 10. Classic baseline at least 30 points below the network | met, 75 points |

## The misses and limits

**It does not work on other countries' plates (mark 8).** I built a second test from Open Images: 246 photos with 331
plates labelled as boxes (CC BY 2.0 photos, from other sources and other countries), and 314 photos with no plate. At
input 800 the network finds none of the 331. It does not call things plates in the 314 photos either (0.025 false
positives per photo). The network has seen only green CCPD plates, so I did not expect much, but I had set the bar at
half, and it is zero.

**The photos I could use are mostly front-on.** CCPD2020 plates are seen nearly straight on. On six Wikimedia photos I
looked at by hand (not a measurement), the network found the plate in five and missed it in the sixth, where the car is
seen at an angle and the plate is steeply tilted. A seventh file was fetched and never looked at. This is the miss:

![A white mini car seen from the front and side, with a plate blurred and outlined in orange](media/failure_angled.jpg)

The model found no plate here. The blur in this picture is mine: I gave the four corners by hand (orange outline), so
that nothing readable is published. It is the failure to remember.

**Mark 2.** Recall on the CCPD2020 photos is 96.5% at 800 and 97.7% at 320. I chose 800 on the composite pictures, where
the plates run small. The official photos are all one big plate, so the smaller size suits them better. On the full
photos 3.5 per cent of the plates are lost, which for a blur tool means 3.5 per cent are shown. I did not change the size
after the run.

**Mark 3 and mark 5.** See the results above. The quad was supposed to be the cheaper blur and the large input the larger
effect; both are smaller than I expected.

**What the test is.** The composite pictures put windows of CCPD2020 photos on Open Images backgrounds. The paste edges
and the sizes are made by me, so 96.7% is for that style of picture, not for plates in the wild. The Open Images test
has boxes, not corners, so "fully covered" there is stricter than for a quad.

## Use

```
pip install -e .
python tools/fetch_model.py --out weights

platecorners blur  photo.jpg --model weights/platecorners.onnx --out blurred.jpg --corners corners.json
platecorners find  photo.jpg --model weights/platecorners.onnx --corners corners.json
```

`blur` writes the blurred photo and, with `--corners`, the plates as JSON (score and four corners each, in the order
top left, top right, bottom right, bottom left). `find` writes only the JSON. Options: `--size` (input size, default
800), `--threshold` (default 0.5), `--grow` (default 0.5), `--box` (a box instead of a quad), `--threads`, and
`--fail-if-none`. Exit codes: 0 done (a notice is printed when no plate was found), 2 a bad command line, an unreadable
photo or a missing model, 3 no plate found with `--fail-if-none` (nothing is written).

`tools/fetch_model.py` downloads the trained network A (11.7 MB) from the
[v0.1.0 release](https://github.com/MUGHEES-V/plate-corners/releases/tag/v0.1.0) of this repository and checks its SHA-256
against `tools/model.sha256`. It is network A as measured above, exported to ONNX (the held-out run used the PyTorch
weights; the export agrees with them on the 40 pictures checked), and it has seen only green Chinese plates. To make the file yourself, train it (below) and run `tools/bench_cpu.py`, which exports it.

```python
from platecorners.infer import OnnxPlates
from platecorners.blur import blur_plates

det = OnnxPlates("weights/platecorners.onnx")
found = det(rgb)                                   # [(score, 4 x 2 corners), ...]
blurred, mask = blur_plates(rgb, [q for _, q in found], grow=0.5)
```

## How it works

1. **Network** (`net.py`). The first three stages of a torchvision ResNet-18 (strides 4, 8 and 16), started from random
   weights, then a small top-down pathway down to one map at a quarter of the input size. Two heads: a heat map for the
   plate centres, and eight numbers per cell, the corner offsets. Nothing in it comes from a pre-trained network.
2. **Decoding** (`decode.py`, plain NumPy). Peaks of the heat map, the top 100, then non-maximum suppression with the
   overlap of the four-sided shapes at 0.5. The corners are put in a fixed order by their geometry, so a tilted plate
   keeps top left at the top left of the text. The order is tested for tilts of up to 30 degrees and all 24 orders of the
   input.
3. **Training data** (`synth.py`). CCPD2020 has one plate per photo. I cut windows from its `train` photos, with and
   without the plate, and paste 0 to 4 of them on Open Images backgrounds that contain no plates, at plate widths drawn
   log-uniformly. That gives pictures with no plate, with several, and with small ones, for free. A piece is softened
   when the background has been enlarged, so that the edge is not a clue.
4. **Input size** (`infer.py`). The long side of the photo is scaled to the size and the rest padded with grey to a
   multiple of 32. The same weights take any size.
5. **Blur** (`blur.py`, `geometry.py`). The quad is grown by a round margin of a fraction of its height, and a Gaussian
   blur with a width of 0.4 of the plate's height goes inside it, and only inside it.
6. **Scoring** (`score.py`). A plate is found when the overlap of its quad with the label is at least 0.5, matched one
   to one with the strongest prediction first. Intervals are 95% bootstrap over pictures.

## Tests

```
pip install -e ".[dev]"
python -m pytest
python tools/mutants.py      # breaks the code in 47 ways and checks that the tests notice each one
```

The tests draw plates on a plain picture, so they need no data and no GPU. They cover the corner order, the geometry, the
decoding, the picture composition, the scoring, the blur, the command line, and an ONNX export that is checked against
PyTorch on a tiny network.

## Data

None of the data is in this repo. To repeat the measurements you need:

- CCPD2020 (`train`, `val` and `test`, the green-plate set), from the links in the
  [CCPD repository](https://github.com/detectRecog/CCPD). The four corners and the plate characters are read from each
  file name (`platecorners/ccpd.py`).
- From [Open Images V5](https://storage.googleapis.com/openimages/web/index.html), the validation and test files
  `*-images-with-rotation.csv`, `*-annotations-bbox.csv` and `*-annotations-human-imagelabels-boxable.csv`, and
  `class-descriptions-boxable.csv`. `tools/fetch_oi.py` picks the photos with a fixed seed and downloads them.

The split is in [PROTOCOL.md](PROTOCOL.md): `train` for training, `val` for tuning, `test` once.

To repeat the measurements: with the data above, run `tools/fetch_oi.py`,
`tools/make_sets.py`, `tools/train.py`, `tools/tune.py`, `tools/leakage.py`, `tools/bench_cpu.py`, `tools/evaluate.py` and
`tools/tables.py`. The held-out script refuses to run twice. Paths are arguments to every script.

## What was run, December 2026

- 65 tests, and 47 of 47 deliberate mistakes caught, on Windows with Python 3.12, and the same on GitHub's Linux machines
  with Python 3.11 and 3.13 ([run 50084682931](https://github.com/MUGHEES-V/plate-corners/actions/runs/50084682931),
  17 December 2026).
- Two networks, both trained on one GPU: network A 12,000 steps of 32 pictures (24 minutes), plates 8 to 240 px, and
  network B 6,000 steps (5 minutes), plates 6 to 60 px. This is far below the 3-hour training budget in the protocol.
- Tuning on 500 composite pictures made from CCPD2020 `val` photos, 928 plates (`results/tuning.json`): the size, the
  threshold and the growth. The growth grid ended too soon the first time (95.8% covered at 0.40) and I made it longer
  before the held-out run (Amendment 1 in the protocol).
- The leakage scan with DINOv2-small (`results/leakage.json`, `results/leakage_eye.json`). No similarity band met the rule
  I had written, so I added the plate characters as the key before the held-out run (Amendment 2).
- The held-out run, once (`results/heldout.json`). Tuning, embedding and the held-out run were made on the processor,
  not on the GPU, because the GPU was in use by another job. The protocol said GPU.
- A check of the false positives on the tuning pictures by eye (`results/fp_audit.json`), and the speed and ONNX
  checks (`results/cpu.json`).
- Six Wikimedia photos run by hand (three of them are shown, because the others had other cars' plates in view), with the pictures above (`results/demo.json`). In `working_taxi.jpg` the model blurred
  the green plate; a small plate on a scooter at the left edge of the photo was missed by the model, and I blurred it by
  hand, outlined in orange.

Not measured: plates of other colours or countries beyond the zero above, night photos, plates seen at a steep angle
(one photo), video, and whether the blur could be undone. The Open Images photos I could download are 640 px copies, and
their original-file checksums could not be checked, because the original files were refused. I downloaded 925 of the
planned 1,160 photos; 246 plate photos and 314 plate-free test photos are the ones left. The pass marks assumed 300 and
400 or more.

## Where this comes from

I worked on finding and blurring number plates for an estate-agency platform. This is a rebuild written from scratch on
public data. It has no code, pictures or figures from that work.

## Credits

- Plate data: [CCPD2020](https://github.com/detectRecog/CCPD), Xu et al., "Towards End-to-End License Plate Detection
  and Recognition: A Large Dataset and Baseline", ECCV 2018. The repository says it is open-source under the MIT
  licence. I did not find separate terms for the images, and I did not check whether the licence covers the car owners'
  privacy. None of its pictures are in this repo. I did not use RodoSol-ALPR (the copy I found says non-commercial) or
  UFPR-ALPR (needs a signed request).
- Other-source test and backgrounds: [Open Images V5](https://storage.googleapis.com/openimages/web/index.html). Photos are
  CC BY 2.0 per photo, as the file's licence column says, with their authors listed in the `manifest.json` that
  `tools/fetch_oi.py` writes (not in this repo); I did not
  read the page for the annotations' CC BY 4.0 licence. None of its pictures are in this repo.
- Embeddings for the leakage scan: [DINOv2-small](https://huggingface.co/facebook/dinov2-small), Apache-2.0 on its model
  card. Its code and weights are not in this repo.
- The ResNet-18 layout comes from torchvision (BSD-3-Clause). Its weights are not used.
- Libraries: PyTorch, ONNX Runtime, OpenCV, NumPy, Pillow, SciPy, Matplotlib.
- Photos, from Wikimedia Commons, all CC BY-SA 4.0, full list with checksums in [tools/photos.json](tools/photos.json):
  [Wuling Hongguang Mini EV, rear, Dongguan](https://commons.wikimedia.org/wiki/File:Wuling_Hongguang_Mini_EV_rear,_Dongguan_China_12_May_2024.jpg) by メイド理世;
  [BYD Qin EV taxi, Sanming](https://commons.wikimedia.org/wiki/File:BYD_Qin_EV_Facelift_Taxi_Sanming_01_2022-07-20.jpg) and
  [Wuling Hongguang Mini EV, Sanming](https://commons.wikimedia.org/wiki/File:Wuling_Hongguang_Mini_EV_Sanming_01_2022-08-22.jpg) by JamesYoung8167.
  `media/working_rear.jpg`, `media/quad_versus_box.jpg`, `media/working_taxi.jpg` and `media/failure_angled.jpg` are
  changed from them (blurred and outlined, shrunk to 1280 px wide) and are under CC BY-SA 4.0. In the first two and
  `working_taxi.jpg` the green outline is from the model, and in `working_taxi.jpg` and `failure_angled.jpg` the orange
  outline is a hand-drawn quad.

The code is under the [MIT licence](LICENSE).
