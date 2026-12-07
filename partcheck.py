"""
partcheck.py - is every CAD part also present in the real photo?

Inputs : CAD render (png), part mask rendered from the CAD (label = stencil value), parts json, real photo.
Output : per-part PRESENT / ABSENT, overlays on CAD + real, report.json / report.csv.

Method (appearance-invariant, no training data needed)
  1. Mask -> label image at CAD resolution (JPEG masks are denoised, see load_label_mask).
  2. Each visible part = connected region of one stencil value.  Parts of the JSON that have no
     visible region in this CAD view (hidden behind other parts) are reported as NOT_VISIBLE.
  3. CAD and photo differ in colour/texture/background, so they are aligned on gradient-magnitude maps
     (ECC affine).  Camera pose of the CAD render is already close to the photo.
  4. For every part region we measure edge energy in the real photo (best position inside a small
     search window) divided by the photo's own flat-surface noise floor.  A fastener that is there has
     hex-edges, washer rim, markings -> high energy.  A missing one leaves a smooth painted surface
     (or an empty hole) -> low energy.   PRESENT if score >= thr.
"""
import csv, json, os
import cv2
import numpy as np

# ------------------------------------------------------------------ IO
def read_bgr(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:                                    # RGBA CAD render -> composite on black
        a = im[..., 3:4].astype(np.float32) / 255
        im = (im[..., :3] * a).astype(np.uint8)
    return im

def read_parts(json_path):
    d = json.load(open(json_path))
    return {int(p["StencilValue"]): p["Name"] for p in list(d.values())[0]}

# ------------------------------------------------------------------ mask
def load_label_mask(path, size_wh, valid_values):
    """Label image (uint8) at CAD size.  Lossless mask -> exact.  JPEG mask -> label IDs are blurred by
    compression (neighbouring IDs differ by < JPEG noise), so: median filter, nearest resize, snap to
    valid IDs.  Names of small parts are then only approximate (flagged 'lossy_mask' in the report)."""
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m.ndim == 2:
        lab = m
    elif np.array_equal(m[..., 0], m[..., 2]):
        lab = m[..., 0]
    else:
        lab = m[..., 2]                                     # BGR: label stored in R
    lossy = path.lower().endswith((".jpg", ".jpeg"))
    if lossy:
        lab = cv2.medianBlur(lab, 5)
    lab = cv2.resize(lab, size_wh, interpolation=cv2.INTER_NEAREST)
    if lossy:
        lab = cv2.medianBlur(lab, 9)
        valid = np.array([0] + sorted(valid_values))
        lut = valid[np.abs(np.arange(256)[:, None] - valid[None, :]).argmin(1)].astype(np.uint8)
        lab = lut[lab]
    return lab, lossy

def _fill(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out

def build_regions(lab, parts, min_area_frac=2e-4, min_solidity=0.7, struct_frac=0.015):
    """Return (regions, visible_ids).  region = dict(name,label,kind,mask(full-res uint8),...)
    kind 'part'   : compact connected region of one label (heads, nuts, bolts, covers ...)
    kind 'washer' : ring of hardware around a head, i.e. site-mask minus head (rings are broken into
                    fragments by JPEG noise, so they are rebuilt from the union of all small labels)."""
    H, W = lab.shape
    A = H * W
    min_area = int(min_area_frac * A)
    structural = np.zeros_like(lab, bool)
    for v in parts:
        mk = (lab == v).astype(np.uint8)
        if mk.sum() == 0:
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
        if st[1:, 4].max() > struct_frac * A:
            structural |= (lab == v)
    regions, seen = [], set()
    for v, name in parts.items():
        mk = (lab == v).astype(np.uint8)
        if mk.sum() < min_area:
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
        for i in range(1, n):
            if st[i, 4] < min_area:
                continue
            reg = (cc == i).astype(np.uint8)
            cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cnts, key=cv2.contourArea)
            sol = cv2.contourArea(c) / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
            if st[i, 4] > struct_frac * A:                  # big structural part (box, cover, plate)
                regions.append(dict(name=name, label=v, kind="structural", mask=reg, area=int(st[i, 4])))
                seen.add(v)
            elif sol >= min_solidity:
                regions.append(dict(name=name, label=v, kind="part", mask=reg, area=int(st[i, 4])))
                seen.add(v)
    # washer rings: hardware = all non-structural labelled pixels, opened to drop thin rim/ringing
    hw = ((lab > 0) & ~structural).astype(np.uint8)
    k = max(3, int(0.0035 * W)) | 1
    hw = cv2.morphologyEx(hw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(hw, connectivity=8)
    heads = [r for r in regions if r["kind"] == "part"]
    for i in range(1, n):
        if st[i, 4] < 3 * min_area:
            continue
        site = (cc == i).astype(np.uint8)
        site = _fill(cv2.morphologyEx(site, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
        inside = [h for h in heads if (site & h["mask"]).sum() > 0.5 * h["mask"].sum()]
        if not inside:
            continue
        hm = np.zeros_like(site)
        for h in inside:
            hm |= cv2.dilate(h["mask"], np.ones((5, 5), np.uint8))
        ring = site & (1 - hm)
        ring = cv2.morphologyEx(ring, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if ring.sum() < 0.8 * hm.sum():                    # no visible washer around this head
            continue
        labs = lab[ring > 0]
        labs = labs[(labs > 0)]
        cand = [x for x in np.unique(labs) if x in parts and x not in [h["label"] for h in inside]]
        if cand:
            counts = [(labs == x).sum() for x in cand]
            v = int(cand[int(np.argmax(counts))])
            nm = parts[v]
        else:
            v, nm = -1, "washer"
        regions.append(dict(name=nm, label=v, kind="washer", mask=ring, area=int(ring.sum())))
    return regions


def uniquify_names(regions, lab, parts):
    """Only used for lossy (JPEG) masks: decoded IDs of neighbouring parts collide.  Re-assign IDs so that
    each JSON part is used at most once (closest unused ID / most-voted ring ID)."""
    try:
        from scipy.optimize import linear_sum_assignment as lsa
    except Exception:
        lsa = None
    def assign(cost):
        if lsa is not None:
            r, c = lsa(cost); return dict(zip(r, c))
        used, out = set(), {}
        for i in np.argsort(cost.min(1)):
            for j in np.argsort(cost[i]):
                if j not in used:
                    used.add(j); out[i] = j; break
        return out
    ids = sorted(parts)
    for kind in ("part", "washer"):
        rs = [r for r in regions if r["kind"] == kind]
        if len(rs) < 2:
            continue
        if kind == "part":
            cost = np.array([[abs(r["label"] - v) + (0 if abs(r["label"] - v) <= 3 else 50) for v in ids] for r in rs], float)
        else:
            cost = np.array([[-float((lab[r["mask"] > 0] == v).sum()) if v in parts else 1e9 for v in ids] for r in rs], float)
            cost[:, [j for j, v in enumerate(ids) if v == 0]] = 1e9
        for i, j in assign(cost).items():
            rs[i]["label"] = ids[j]; rs[i]["name"] = parts[ids[j]]
    return regions

# ------------------------------------------------------------------ alignment + scoring
def grad_mag(bgr, scale, sigma):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), sigma)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), g

def global_align(cad, real, fg, scale=0.25):
    """ECC affine on gradient-magnitude maps, CAD -> real. Returns 2x3 at full resolution."""
    fc = grad_mag(cad, scale, 2.0)[0]
    fr = grad_mag(real, scale, 2.0)[0]
    fc /= fc.max() + 1e-6
    fr /= fr.max() + 1e-6
    m = cv2.erode(cv2.resize(fg, (fc.shape[1], fc.shape[0]), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8))
    w = np.eye(2, 3, dtype=np.float32)
    try:
        _, w = cv2.findTransformECC(fc, fr, w, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), m, 5)
    except cv2.error:
        pass
    w[:, 2] /= scale
    return w

def score_regions(regions, real, fg, A, work_w=1008, search=8):
    """Edge energy of every region in the real photo / photo's flat-surface noise floor."""
    H, W = real.shape[:2]
    sc = work_w / W
    mag, gray = grad_mag(real, sc, 1.2)
    h, w = mag.shape
    A3 = np.vstack([A, [0, 0, 1]]).astype(np.float32)
    M = (np.diag([sc, sc, 1.0]).astype(np.float32) @ A3)[:2]          # CAD full-res px -> real work px
    allm = np.zeros((h, w), np.uint8)
    for r in regions:
        if r["kind"] != "structural":
            allm |= cv2.warpAffine(r["mask"], M, (w, h), flags=cv2.INTER_NEAREST)
    fgw = cv2.warpAffine(fg, M, (w, h), flags=cv2.INTER_NEAREST)
    flat = (cv2.erode(fgw, np.ones((31, 31), np.uint8)) > 0) & (cv2.dilate(allm, np.ones((41, 41), np.uint8)) == 0)
    n0 = max(float(np.percentile(mag[flat], 25)) if flat.sum() > 500 else 1.0, 0.3)
    for r in regions:
        if r["kind"] == "structural":
            continue
        m = cv2.warpAffine(r["mask"], M, (w, h), flags=cv2.INTER_NEAREST)
        best = (-1.0, 0, 0)
        for dy in range(-search, search + 1, 2):
            for dx in range(-search, search + 1, 2):
                mm = cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_NEAREST)
                if mm.sum() < 5:
                    continue
                e = float(mag[mm > 0].mean())
                if e > best[0]:
                    best = (e, dx, dy)
        e, dx, dy = best
        r["shift_px"] = (int(dx / sc), int(dy / sc))
        r["score"] = e / n0                                           # edge energy over noise floor
        mm = cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_NEAREST)
        r["texture"] = float(gray[mm > 0].std())                      # grey-level spread inside the part
    return regions, n0, sc, M

# ------------------------------------------------------------------ top level
def run(cad_path, mask_path, json_path, real_path, out_dir, thr=75.0, tex_thr=14.0, band=0.2, tag=None):
    os.makedirs(out_dir, exist_ok=True)
    tag = tag or os.path.splitext(os.path.basename(real_path))[0]
    parts = read_parts(json_path)
    cad = read_bgr(cad_path)
    H, W = cad.shape[:2]
    real = read_bgr(real_path)
    if real.shape[:2] != (H, W):
        real = cv2.resize(real, (W, H), interpolation=cv2.INTER_AREA)
    lab, lossy = load_label_mask(mask_path, (W, H), parts.keys())
    fg = (lab > 0).astype(np.uint8)
    regions = build_regions(lab, parts)
    if lossy:
        regions = uniquify_names(regions, lab, parts)
    A = global_align(cad, real, fg)
    regions, n0, sc, M = score_regions(regions, real, fg, A)

    rows = []
    for r in regions:
        if r["kind"] == "structural":
            continue
        s, t = r["score"], r["texture"]
        status = "PRESENT" if (s >= thr and t >= tex_thr) else "ABSENT"
        conf = "low" if (abs(s - thr) < band * thr or abs(t - tex_thr) < band * tex_thr) else "ok"
        ys, xs = np.nonzero(r["mask"])
        r["status"] = status
        rows.append(dict(part=r["name"], kind=r["kind"], mask_label=r["label"], status=status, edge_score=round(s, 1), texture=round(t, 1),
                         confidence=conf, center_xy=[int(xs.mean()), int(ys.mean())], area_px=r["area"],
                         name_is_approximate=bool(lossy and r["kind"] == "washer" or lossy and r["area"] < 6000)))
    listed = set(r["part"] for r in rows)
    structural = [r["name"] for r in regions if r["kind"] == "structural"]
    not_visible = [n for n in parts.values() if n not in listed and n not in structural]
    report = dict(real_image=os.path.basename(real_path), thresholds=dict(edge_score=thr, texture=tex_thr), noise_floor=round(n0, 3),
                  lossy_mask=lossy, parts=rows, structural_parts_ignored=structural,
                  not_visible_in_this_view=not_visible,
                  summary=dict(present=sum(r["status"] == "PRESENT" for r in rows),
                               absent=sum(r["status"] == "ABSENT" for r in rows)))
    json.dump(report, open(os.path.join(out_dir, f"{tag}_report.json"), "w"), indent=1)
    with open(os.path.join(out_dir, f"{tag}_report.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    draw(cad, real, regions, A, M, sc, out_dir, tag, thr)
    return report

GREEN, RED = (60, 200, 60), (40, 40, 235)

def _overlay(img, masks_status, scale_out, label_fn):
    out = img.copy()
    ov = out.copy()
    for m, st, txt in masks_status:
        col = GREEN if st == "PRESENT" else RED
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if st == "ABSENT":
            cv2.drawContours(ov, cnts, -1, col, -1)
        cv2.drawContours(out, cnts, -1, col, max(3, int(img.shape[1] / 300)))
    out = cv2.addWeighted(ov, 0.35, out, 0.65, 0) if any(s == "ABSENT" for _, s, _ in masks_status) else out
    return out

def draw(cad, real, regions, A, M, sc, out_dir, tag, thr):
    H, W = cad.shape[:2]
    Af = np.vstack([A, [0, 0, 1]]).astype(np.float32)[:2]
    cad_items, real_items = [], []
    for r in regions:
        if r["kind"] == "structural" or "status" not in r:
            continue
        cad_items.append((r["mask"], r["status"], r["name"]))
        dx, dy = r["shift_px"]
        T = np.float32([[1, 0, dx], [0, 1, dy]])
        mr = cv2.warpAffine(r["mask"], Af, (W, H), flags=cv2.INTER_NEAREST)
        mr = cv2.warpAffine(mr, T, (W, H), flags=cv2.INTER_NEAREST)
        real_items.append((mr, r["status"], r["name"]))
    a = _overlay(cad, cad_items, 1, None)
    b = _overlay(real, real_items, 1, None)
    # label absent parts on both panels
    def short(n): return n if len(n) <= 20 else n[:9] + ".." + n[-9:]
    fs = W / 1300
    for img, items in ((a, cad_items), (b, real_items)):
        placed = []
        for m, st, nm in items:
            if st != "ABSENT":
                continue
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            txt = "ABSENT: " + short(nm)
            (tw_, th_), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 4)
            x = int(min(max(xs.mean() - tw_ / 2, 5), W - tw_ - 5))
            y = int(ys.min()) - 25                                   # above the part
            def hit(yy): return any(abs(yy - py) < th_ + 12 and abs(x - px) < max(tw_, pw) for px, py, pw in placed)
            if y < th_ + 5 or hit(y):
                y = int(ys.max()) + th_ + 25                         # else below the part
            if hit(y):
                y += th_ + 15
            placed.append((x, y, tw_))
            cv2.line(img, (int(xs.mean()), y - th_ // 2 if y > ys.max() else y + 5), (int(xs.mean()), int(ys.min() if y < ys.min() else ys.max())), (70, 70, 255), 3)
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 9)
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (70, 70, 255), 4)
    tw = 1500
    def rs(x): return cv2.resize(x, (tw, int(tw * x.shape[0] / x.shape[1])), interpolation=cv2.INTER_AREA)
    a, b = rs(a), rs(b)
    for im, t in ((a, "CAD: green = part checked & present, red = absent in real"), (b, "REAL: green = present, red = ABSENT")):
        cv2.putText(im, t, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(im, t, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(out_dir, f"{tag}_CAD_highlight.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(os.path.join(out_dir, f"{tag}_REAL_highlight.jpg"), b, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(os.path.join(out_dir, f"{tag}_side_by_side.jpg"), np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 88])
