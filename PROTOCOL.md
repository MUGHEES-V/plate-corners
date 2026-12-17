# Protocol

Written on 17 December 2026, before any test-side picture was run through the network or the embedding model. The
git history shows the order: this file and the code first, then the training, the tuning, the leakage scan, and the
held-out run last.

## What I had seen before this was written

- The file names of the CCPD2020 `val` photos, and 200 of those photos' corner points as numbers (plate width 135 to 280
  pixels, median 220, in photos of 1160 x 720). Six `val` photos with their four corners drawn on them, to check the
  corner order. The order in the file name is bottom-right, bottom-left, top-left, top-right; drawn, it is as I convert it.
- The number of photos in each official CCPD2020 split: 5,769 train, 1,001 val, 5,006 test. No `test` photo has been
  opened and no `test` file name has been parsed.
- The Open Images label files: how many plate boxes and plate-free verifications each side has. One Open Images test
  photo was fetched to see how fast the server answers, and only its size was read. The 640-pixel and original copies
  of the rest were downloaded by script and have not been looked at.
- Nothing has been run through a network. No network has been trained.

What the benchmark's plate-free source, Open Images, was labelled for is known: a person looked at each photo listed as
"plate-free" and said there is no plate in it. Plates that nobody boxed in the other photos are not known.

## Data and split

| Role | Tuning side | Test side |
|---|---|---|
| One plate per photo, with four corners | CCPD2020 `val`, 1,001 photos | CCPD2020 `test`, 5,006 photos |
| Training only | CCPD2020 `train`, 5,769 photos | none |
| Plate-free backgrounds | Open Images validation: 400 photos, of which every fifth by id is kept for tuning | Open Images test: 400 photos |
| Plate photos from another source, with boxes | none used | Open Images test, 300 photos |

Open Images photos are chosen with a fixed seed (`tools/fetch_oi.py`). A test photo is dropped when its author has a photo
on the validation side, so the two sides share no author. Photos with a plate box marked as a group or a depiction, and
photos with a rotation flag, are left out. Plate-free backgrounds are of two kinds: photos a person verified as having no
plate (many of them show a car), and photos with no vehicle labelled at all.

**What is made.** Every CCPD2020 photo has exactly one plate. Pictures with no plate or with several are made by pasting
windows cut from those photos onto a plate-free Open Images background (`platecorners/synth.py`): windows that hold a
plate, at a plate width drawn log-uniformly, and windows from elsewhere in a photo that hold none, so that a pasted edge
says nothing. Composite pictures are 1280 x 720 pixels, hold 0 to 4 plates of 12 to 260 pixels in width, and are
written as JPEG. The network is trained on such pictures at 640 x 384 with plates of 8 to 240 pixels (model A) and,
for comparison, at 384 x 256 with plates of 6 to 60 pixels (model B).

**What this can show.** Whether plates are found and covered when there are none or several, and how the miss rate
depends on plate width. **What it cannot show.** Every plate is a green Chinese plate from one family of car parks.
Backgrounds and plates were not photographed together, so shadows, reflections and perspective on a pasted window are
the window's own and not the background's. A network might use the seam of a pasted window. Windows without a plate
are pasted the same way to take that away, but I cannot prove it is gone. CCPD2020 photos can show a second car with an
unlabelled plate, so false positives on CCPD are in part not mistakes, and precision there is a lower bound. Open Images
is the only test with a different source, other countries and plate styles, and its boxes are rectangles around a plate,
not corners.

## Near-twins (leakage)

DINOv2-small (`facebook/dinov2-small`, Apache-2.0) embeds every CCPD2020 photo (full photo squeezed to 224 x 350). A test
photo is a near-twin when its largest cosine similarity to any `train` or `val` photo reaches a threshold. The threshold
is chosen by eye: `tools/leakage.py bands` writes contact sheets of 12 random pairs for each 0.05 band of similarity, I
look at them, and the threshold goes at the lowest band in which at least 10 of the 12 pairs show the same car or the
same scene from the same camera position. The sheets show plates and stay out of the repo. My judgement band by band is
written to `results/leakage_eye.json` by hand. The same plate characters on both sides are counted as a second key; only
counts are written. Every test result is given on the full test set and on the test set without the near-twins. For a
composite picture, a picture counts as a near-twin when any plate in it comes from one.

## Choosing the settings (tuning side only, `tools/tune.py`)

500 composite pictures made from CCPD2020 `val` photos on the tuning backgrounds. Both networks are run at input sizes
160, 224, 320, 448, 640, 800, 1024, 1280 and 1600 (the longer side of the picture, in pixels).

- **Input size**: the smallest size whose best F1 (precision and recall at quad IoU 0.5) is within 0.01 of the best F1
  over all sizes.
- **Score threshold**: the threshold with the best F1 at that size.
- **Growth**: the blurred quad is grown by a round margin of a fraction of its own height. I take the smallest fraction in
  0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40 at which at least 98 per cent of the plates that were found are
  fully inside the blur. The same rule is applied to the bounding box of each quad for the box blur.
- **Look at the false positives**: on the tuning pictures I look at the strongest false positives by eye and say how many
  are an unlabelled plate.

Rules for the other choices were fixed above and nothing else is tuned. The training budget is below.

## Definitions

- **Found**: a predicted quad has intersection over union of at least 0.5 with a plate's labelled quad. One prediction
  matches at most one plate, strongest first. For Open Images the box around the predicted quad is compared with the
  labelled box, also at 0.5.
- **Recall, precision**: found plates over labelled plates; matched predictions over predictions.
- **Fully covered**: every pixel of the labelled plate is inside the blurred region. Plates that were not found count as
  not covered unless another prediction happens to cover them. Reported for all plates and for the found ones.
- **Cost**: the share of the picture that is blurred.
- **Plate width at the input**: the plate's width in the labelled picture, times the input size divided by the picture's
  longer side.
- **Intervals**: 95 per cent, from 2,000 resamplings of the pictures with replacement. Two candidates whose difference lies
  inside the interval of the paired difference are not ranked.

## Training budget

Model A: 12,000 steps of 32 pictures, AdamW, learning rate 2e-3 with cosine decay, bfloat16. Model B: 6,000 steps of 32.
Both with fixed seeds. I expect about 70 and 25 minutes. All GPU work for the repo (both trainings, tuning, embeddings and
the held-out run) is meant to stay under 2.5 hours, with 3 hours as the ceiling. No other run is made and no step count is
changed after the first training run. The network has no pretrained weights.

## Baselines

1. A classic edge-and-contour plate finder (`tools/baseline_classic.py`), no training, set by eye on a few tuning pictures.
2. Quad blur against box blur from the same predictions.
3. The same weights run at input size 640, which is where a detector's default tends to sit, against the size chosen.
4. Model B against model A, to show that where plates are lost depends on the plate widths a network was trained on.

## Pass marks for the one held-out run

All on the test side, at the frozen input size, threshold and growth, unless said otherwise. Point estimates decide;
intervals are reported next to them.

1. Composite pictures, plates at least 24 pixels wide at the input: recall at least 0.95 and precision at least 0.95.
2. CCPD2020 test photos as they are: recall at least 0.98 and precision at least 0.95.
3. Composite pictures, after growth: at least 0.95 of the found plates fully covered, and the quad blur costs a smaller
   share of the picture than the box blur at its own chosen growth (pictures with plates).
4. Growth earns its place: the fully covered share of found plates at the chosen growth is at least 10 points above that at
   no growth.
5. Input size: over all plates of the composite pictures, recall at 1280 is at least 0.05 above recall at 640, with the
   interval of the paired difference above zero.
6. Pooled over all input sizes, there is a plate width from which recall stays at least 0.9, and it is at most 32 pixels.
7. Leakage: on the composite pictures and on the CCPD2020 test photos, recall without the near-twins differs from recall on
   the full set by at most 0.01.
8. Open Images (another source), at the frozen size: recall at box IoU 0.5 of at least 0.5 for plates at least 24 pixels
   wide at the input, and at most 0.10 false positives per plate-free photo.
9. Speed and export: the median time for one 1280 x 720 photo, with the blur, on this PC's processor with ONNX Runtime's
   default threads is at most 1.0 second; the ONNX file gives the same plates as PyTorch on all 40 tuning pictures used,
   with corners within 0.5 pixel.
10. The classic baseline's recall is at least 30 points below the network's on the same first 400 composite pictures.

Model B has no mark. The run is made once. Whatever it shows is reported, and nothing is changed afterwards.

## Amendment 1, 17 December 2026, before the held-out run and before any test picture was used

The first tuning pass (tools/tune.py on the 500 tuning pictures, both networks trained) gave, for network A: size 800
(F1 0.981; 1024 and 1280 give 0.985, 160 gives 0.640), score threshold 0.5. For the growth, the protocol rule
("smallest fraction at which at least 98 per cent of found plates are fully covered") was not met by any fraction on the
grid: at 0.40, the top of the grid, 95.8 per cent of found plates were fully covered by the quad and 98.3 per cent by the
box. The protocol did not say what to do then, and the script took the largest fraction.

Because "fully covered" is strict (one pixel of the labelled plate outside the blur is a failure) and because a
quad and a box cannot be compared at one growth when they do not reach the same coverage, I extend the grid with 0.50,
0.60 and 0.80 and run the tuning again. The rule stays as written. If the rule is still not met at 0.80, the largest
fraction is taken and this is reported. The comparison of quad and box at matching coverage (the cost of each at the
smallest growth that reaches a given coverage on the tuning pictures) is added to the report. The pass marks do not
change. The first pass is kept in the tuning file's history only through this note; the numbers above are from it.

## Amendment 2, 17 December 2026, before the held-out run and before any test photo was run through a detector

The tuning rerun with the longer grid gave, for network A: size 800, threshold 0.5, growth 0.50 for the quad blur and
0.40 for the box blur (network B: size 640, threshold 0.6, growth 0.8). Network A is the frozen model (`platecorners/
frozen.json`, committed with the tuning result).

The embeddings are made and the contact sheets looked at. The rule for the leakage threshold ("the lowest band in which
at least 10 of the 12 pairs show the same car or the same scene from the same camera position") is met by no band. I looked
at 6 of the 20 sheets (band 0.75 sheet 0, 0.85 sheet 0, both sheets of 0.90 and of 0.95), all the high ones. Almost every
pair, even at 0.95 and above, is two different cars of the same model, parked in similar places. Only 2 of the 36 pairs
looked at were the same car. DINOv2 similarity finds the same model of car, not the same car. The lower bands are
less similar, so they cannot meet the rule either. The judgement is written in `results/leakage_eye.json`.

What does find the same car is the second key. The plate characters of the test photo are in `train` or `val` for
1,777 of the 5,006 test photos. The rule I use instead, fixed here before any held-out run: a CCPD2020 test photo is a
near-twin when its plate characters also appear in `train` or `val`, or when its largest similarity to a `train` or `val`
photo is at least 0.95 (the top band; 44 photos, 22 of which share a plate). A composite picture is a near-twin when any
plate in it comes from a near-twin photo. The characters themselves never leave the scan; only counts are written. The
pass marks do not change. The reader should know that 35 per cent of the official test photos share a car with the
training side, which is why the cleaned figure is the more honest one for the CCPD2020 test.

## After the held-out run, 17 December 2026

The run was made once, with `tools/evaluate.py`, on the processor. Marks 1, 4, 6, 7, 9 and 10 were met. Marks 2, 3, 5 and 8
were missed (the README gives the numbers). Nothing was changed afterwards. What differs from the text above:

- Tuning, embedding and the held-out run ran on the processor, not the GPU, because another job held the GPU lock. Only
  the two trainings used the GPU. The result does not depend on the device beyond rounding.
- Training used about 29 GPU minutes in all, far below the budget.
- Open Images: 246 photos with plates (331 plates) and 314 photos without plates on the test side, and 254 training and 64
  tuning backgrounds, not the 300, 400 and 400 planned. About 235 downloads failed (Flickr refused or the photo was gone).
  Almost all of the downloaded photos are 640 px copies, because the originals were refused, so the MD5 check could not
  be made for them.
- The near-twin rule is the one in Amendment 2. I looked at 6 of the 20 contact sheets.
- Before the run, `tools/evaluate.py` was tried on the tuning side with stand-in files (CCPD2020 `val` photos in a
  scratch folder named `test`, Open Images `val` photos), to check that it and `tools/tables.py` ran to the end. The
  options `--oi-side` and a results folder for `tools/tables.py` were added for that. No test photo was used.
- Mark 9 was timed on the tuning composites, which are 1280 x 720 already.
