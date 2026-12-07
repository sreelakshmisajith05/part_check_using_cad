# CAD vs Real: part presence check (Experts AI assignment)

## Run (Windows / any OS)
Quick start: `pip install opencv-python numpy scipy` then double-click `run_samples.bat` (or `sh run_samples.sh`).
Inputs are in `sample_data/front` (front view, 4 real photos) and `sample_data/back` (back view, 1 real photo).

General usage:
```
pip install opencv-python numpy scipy
python run_check.py --cad FG_00.png --mask Mask_00_00.png --json 0000.json ^
       --real BG_00.webp BG_00_TestImage.png --out results
```
Outputs per real image: `<name>_side_by_side.jpg` (CAD | REAL, green = present, red = ABSENT),
`_CAD_highlight.jpg`, `_REAL_highlight.jpg`, `_report.json`, `_report.csv`.
`not_visible_in_this_view` lists JSON parts that have no pixels in the CAD mask (hidden behind other parts),
so presence cannot be judged from this viewpoint.

## Problem 1: method (classical CV, no training data)
1. Mask -> label image. Lossless mask = exact. JPEG mask = median filter + snap to valid stencil IDs.
2. Regions: connected component per stencil value; washers rebuilt as ring around each head.
3. Align CAD to photo: ECC affine on gradient-magnitude maps (appearance invariant; CAD is teal, photo is grey).
4. Per region, search +-8 px (at 1008 px width) and compute
   - edge score = mean gradient energy / flat-surface noise floor of the photo
   - texture = grey-level std inside the region
   PRESENT iff edge >= 75 AND texture >= 14.  Two cues because each alone fails on one case:
   edge energy misses a scribbled-over head; texture alone is fooled by an empty bolt hole.
5. Low-confidence flag when a score is within 20 % of its threshold.

Results on the supplied data: BG_00 all present; TestImage: TR bolt head + washer absent;
TestImage2 (edited around a bolt that is still there): nothing absent; TestImage3: TL head absent, washer present;
back view: both upper M8 bolts absent, both lower present.

Known limits: thresholds calibrated on this small sample; JPEG masks blur neighbouring stencil IDs, so names of
small parts are approximate (flagged `name_is_approximate`) - use the PNG/BMP mask for exact naming;
side bolts that are only a thin sliver in the CAD view are filtered out as too small/non-compact.

## Problem 2: architecture for position / dimension verification
Diagram: `architecture_diagram.png`

```
 Real photo(s) + CAD (STEP/mesh) + BOM json
        |
 [1 Pose estimation]  CAD->camera pose: render candidates, refine with silhouette/edge alignment
        |              (or PnP on known anchor features; multi-view if available) + camera intrinsics
 [2 CAD renderer]     synthetic render, per-part ID mask, depth map, per-part 3D bbox / keypoints
        |
 [3 Part localisation in real image]
        |   a) promptable segmentation (SAM-class) seeded by projected CAD parts
        |   b) learned part detector / instance segmenter trained on synthetic renders
        |      (domain randomisation: textures, lighting, backgrounds) + few real photos
        |   c) feature matching (DINOv2-style patch features) CAD render <-> photo per part
        |
 [4 Verification per part]
        |   presence    : confidence of (3) + appearance score (this repo's edge/texture cue as a cheap prior)
        |   position    : reprojection error of part centroid/keypoints vs CAD projection (px -> mm via
        |                 scale from known part size or depth), refine with PnP per part
        |   orientation : hex-head rotation / angle from segmentation contour vs CAD
        |   dimension   : measured width/height/diameter from contour (calibrated by a reference part
        |                 such as plate width) vs CAD +- tolerance; depth cues from stereo / monocular depth
        |   wrong part  : classifier on crop (M8 vs M10, washer size)
        |
 [5 Decision + report] per-part PRESENT / MISPLACED(dx,dy,mm) / WRONG_SIZE / ABSENT, confidence,
                       overlay images, JSON for MES/QA; low confidence -> human review queue
        |
 [6 MLOps] threshold calibration on labelled pass/fail set, drift monitoring, active learning from reviews
```
