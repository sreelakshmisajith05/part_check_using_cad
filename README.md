# Part Check Using CAD

Classical computer-vision pipeline that verifies whether parts in a CAD assembly render are present in real inspection photos—without requiring any training data.

Given a CAD foreground render, a part-ID stencil mask, a part-mapping JSON file, and one or more real photos, the tool aligns the CAD view to each photo and checks each visible fastener or component for presence.

## How It Works

1. **Label mask decoding**: Reads lossless PNG/BMP stencil masks directly, or applies median filtering and nearest-valid-ID snapping for JPEG-compressed masks.
2. **Region extraction**: Builds connected-component masks per stencil ID (`part` vs. large `structural` parts) and reconstructs `washer` rings around fastener heads.
3. **Appearance-invariant alignment**: Aligns the CAD render to the real photo using ECC affine registration on gradient-magnitude maps (robust to color and material differences between CAD and real images).
4. **Presence scoring**: Searches a `±8 px` window (at `1008 px` working width) around each part and computes:
   - **Edge score**: mean gradient energy normalized by the photo's flat-surface noise floor.
   - **Texture**: grey-level standard deviation inside the region.
   A part is marked `PRESENT` when `edge_score >= 75.0` and `texture >= 14.0` (both cues are used because edge energy alone can be triggered by surface marks, while texture alone can be fooled by an empty bolt hole).
5. **Confidence flagging**: Marks `confidence: "low"` when either metric falls within `20%` of its threshold.

## Setup

Install Python dependencies:

```bash
pip install opencv-python numpy scipy
```

## Quick Start

Run on the included sample front and back views (`sample_data/front` and `sample_data/back`):

- **Windows**: double-click `run_samples.bat` or run:
  ```bat
  run_samples.bat
  ```
- **Linux / macOS**:
  ```bash
  sh run_samples.sh
  ```

## CLI Usage

```bash
python run_check.py \
  --cad sample_data/front/FG_00.png \
  --mask sample_data/front/Mask_00_00__1_.jpg \
  --json sample_data/front/0000.json \
  --real sample_data/front/BG_00.webp sample_data/front/BG_00_TestImage.png \
  --out results/front
```

### Arguments

| Flag | Required | Default | Description |
| --- | --- | --- | --- |
| `--cad` | Yes | — | Path to CAD render image |
| `--mask` | Yes | — | Path to CAD part-ID stencil mask |
| `--json` | Yes | — | Path to JSON mapping `StencilValue` to part `Name` |
| `--real` | Yes | — | One or more real inspection photo paths |
| `--out` | No | `results` | Output directory for reports and overlays |
| `--thr` | No | `75.0` | Edge-energy / noise-floor threshold |
| `--tex` | No | `14.0` | Grey-level standard deviation threshold inside the part |

## Outputs

For each real image `<name>`, the following files are written to `--out`:

- `<name>_side_by_side.jpg` — CAD and real photo comparison (`green` = `PRESENT`, `red` = `ABSENT`)
- `<name>_CAD_highlight.jpg` — Highlighted CAD overlay
- `<name>_REAL_highlight.jpg` — Highlighted real photo overlay
- `<name>_report.json` — Per-part status, scores, confidence, coordinates, structural parts ignored, and `not_visible_in_this_view` parts
- `<name>_report.csv` — Tabular per-part summary

### Sample Results (`sample_data/`)

- **Front view (`4` photos)**:
  - `BG_00.webp`: all `12` checked parts present
  - `BG_00_TestImage.png`: top-right bolt head and washer detected as `ABSENT`
  - `BG_00_TestImage2.png`: all `12` checked parts present (edited background around an intact bolt)
  - `BG_00_TestImage3.webp`: top-left bolt head `ABSENT`, washer `PRESENT`
- **Back view (`1` photo)**:
  - `BG_00__1_.png`: both upper M8 bolts (`Bolts_M8_1`, `Bolts_M8_2`) detected as `ABSENT`; lower bolts and M10 nut/washer `PRESENT`

## Limitations

- Thresholds (`--thr 75.0`, `--tex 14.0`) are calibrated on the included sample dataset and may need tuning for different lighting or camera setups.
- JPEG-compressed masks blur adjacent stencil IDs; small part/washer names are flagged with `name_is_approximate: true`. Use a lossless PNG/BMP mask for exact part naming.
- Thin side-profile fasteners with small or low-solidity projections in the CAD view are filtered out.

## Extending to Position & Dimension Verification

To evolve this baseline into full 6-DoF / dimensional QA:

```text
Real photo(s) + CAD (STEP/mesh) + BOM json
       |
[1] Pose estimation      Render candidate poses, refine via silhouette/edge alignment or PnP
       |
[2] CAD renderer         Synthetic render, per-part ID mask, depth map, 3D bbox / keypoints
       |
[3] Part localization    Promptable segmentation (SAM) + synthetic-trained detector + DINOv2 matching
       |
[4] Per-part checks      Presence | Reprojection position error (mm) | Orientation | Dimension | Wrong part
       |
[5] Decision & MLOps     PRESENT / MISPLACED / WRONG_SIZE / ABSENT + low-confidence human review loop
```
