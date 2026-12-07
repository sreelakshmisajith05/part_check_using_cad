"""CLI:  python run_check.py --cad CAD.png --mask MASK.png --json PARTS.json --real REAL.jpg --out results"""
import argparse, json
from partcheck import run
ap = argparse.ArgumentParser()
ap.add_argument("--cad", required=True); ap.add_argument("--mask", required=True)
ap.add_argument("--json", required=True); ap.add_argument("--real", required=True, nargs="+")
ap.add_argument("--out", default="results"); ap.add_argument("--thr", type=float, default=75.0, help="edge-energy/noise-floor threshold (calibrated on sample data)")
ap.add_argument("--tex", type=float, default=14.0, help="grey-level std threshold inside the part")
a = ap.parse_args()
for r in a.real:
    rep = run(a.cad, a.mask, a.json, r, a.out, thr=a.thr, tex_thr=a.tex)
    print(f"\n=== {rep['real_image']}  present={rep['summary']['present']} absent={rep['summary']['absent']}  (lossy mask: {rep['lossy_mask']})")
    for p in rep["parts"]:
        print(f"  {p['status']:8s} {p['part'][:34]:34s} {p['kind']:7s} edge={p['edge_score']:6.1f} tex={p['texture']:5.1f} conf={p['confidence']} at {p['center_xy']}")
    print("  not visible in this CAD view:", len(rep["not_visible_in_this_view"]), "parts")
