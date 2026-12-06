"""Cut HERIDAL person crops and distractor crops (RGBA, person/object-tight soft alpha) for the simulator.

Reads ONLY the "croppool" photos listed in data/heridal_yolo/splits.json (written by
training/heridal_prep.py convert): photos the detector never trains on. Refuses to run if any requested
photo is in the test split (TARGETS T-PER-2 / PLAN section 2.1 rule 1: the 101 test photos are never used
for sim crops), whether the overlap comes from splits.json, from the VOC ImageSets test list, or from a
file that sits under a directory named "test". Train/val photos are never read either: only croppool stems.

Masks. The person box is NOT made opaque (that pasted a square of the photo's original ground into the sim).
cv2.grabCut is seeded with the box as probable foreground and the crop margin as definite background
(5 iterations). If grabCut keeps < 10% or > 80% of the box, a soft ellipse inside the box is used instead
(the fallback is recorded per crop in index.csv, column mask). The binary mask is cleaned (small components
dropped), feathered with a Gaussian (sigma = --feather-px, default 1.0 px, i.e. a 1-2 px soft edge), forced
to 0 on the crop border, and the crop is trimmed to the mask's bounding box + --pad px so the crop's long
side equals the object's length (the simulator scales the long side to the object length).

Distractors. Salient non-person objects (rocks, bags, debris, clothing-like blobs) from the SAME croppool
photos: local colour-contrast saliency (Lab distance to a heavily blurred background) on a 1/4-scale image,
connected components whose size falls in the person-crop size range, rejected if they intersect any person
box expanded by one box size on every side (IoU 0 with a 1-box margin), then masked the same way; candidates
grabCut cannot separate (would need the ellipse fallback) are skipped, and the most salient --n-distractors
remaining candidates (at most --per-photo per photo) are kept. Only
photos with at least one labelled person are used (photos with empty annotation stubs may show unlabelled
people; research 02). Residual risk: an unlabelled person in a used photo could still be cut as a
distractor (not checked by hand).

Output (flat, one index per directory; crop_file is the bare file name):
  data/crops/person/<stem>_<k>.png          + data/crops/person/index.csv
  data/crops/distractor/<stem>_d<k>.png     + data/crops/distractor/index.csv
  data/crops/qa_person.png, data/crops/qa_distractor.png   (--qa: 24 crops on flat grey and on a LINZ patch)

  .venv/bin/python -I training/extract_crops.py --voc data/heridal_voc/heridal_keras_retinanet_voc \
      --splits data/heridal_yolo/splits.json --out data/crops --classes person --n-distractors 200 --qa
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
PERSON_COLS = ["crop_file", "source_stem", "obj_idx", "label", "x1", "y1", "x2", "y2", "crop_x1", "crop_y1",
               "crop_x2", "crop_y2", "box_w", "box_h", "img_w", "img_h", "mask", "fg_frac"]
DIST_COLS = ["crop_file", "source_stem", "obj_idx", "label", "x1", "y1", "x2", "y2", "crop_x1", "crop_y1",
             "crop_x2", "crop_y2", "box_w", "box_h", "img_w", "img_h", "mask", "fg_frac", "saliency"]


class TestSplitError(RuntimeError):
    pass


# ------------------------------------------------------------------ inputs (croppool only)

def _index_by_stem(root: Path, exts) -> dict:
    idx = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in exts:
            idx.setdefault(p.stem, []).append(p)
    return idx


def _resolve(root: Path, sub: str, stem: str, exts, fallback: dict) -> Path:
    for e in exts:
        p = root / sub / f"{stem}{e}"
        if p.is_file():
            return p
    hits = fallback.get(stem, [])
    if len(hits) != 1:
        raise FileNotFoundError(f"{stem}: expected exactly one file under {root}, found {len(hits)}")
    return hits[0]


def _test_stems(splits: dict, voc: Path) -> set:
    test = set(splits.get("test", []))
    f = voc / "ImageSets" / "Main" / "test.txt"
    if f.is_file():
        test |= {l.strip().split()[0] for l in f.read_text().splitlines() if l.strip()}
    return test


def croppool_items(voc: Path, splits_path: Path, classes=None):
    """Yield (stem, image path, xml path, person boxes [(x1,y1,x2,y2,label,obj_idx)]) for croppool photos only."""
    splits = json.loads(Path(splits_path).read_text())
    if "croppool" not in splits:
        raise KeyError(f"{splits_path} has no 'croppool' key")
    pool = sorted(set(splits["croppool"]))
    bad = sorted(set(pool) & _test_stems(splits, voc))
    if bad:
        raise TestSplitError(f"refusing: {len(bad)} croppool photos are in the TEST split, e.g. {bad[:5]}")
    xml_idx, img_idx = _index_by_stem(voc, (".xml",)), _index_by_stem(voc, IMG_EXT)
    items = []
    for stem in pool:   # resolve and check everything before writing anything
        xml_p = _resolve(voc, "Annotations", stem, (".xml",), xml_idx)
        img_p = _resolve(voc, "JPEGImages", stem, IMG_EXT, img_idx)
        for p in (xml_p, img_p):
            if any(part.lower() == "test" for part in p.relative_to(voc).parts[:-1]):
                raise TestSplitError(f"refusing: {p} is under a test directory")
        boxes = []
        for k, o in enumerate(ET.parse(xml_p).getroot().iter("object")):
            label = (o.findtext("name") or "").strip()
            if classes and label not in classes:
                continue
            b = o.find("bndbox")
            boxes.append(tuple(float(b.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax")) + (label, k))
        items.append((stem, img_p, xml_p, boxes))
    return items


# ------------------------------------------------------------------ masks

def ellipse_alpha(h: int, w: int, box) -> np.ndarray:
    """Soft ellipse inscribed in box (crop coordinates), the grabCut fallback."""
    x1, y1, x2, y2 = box
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    rx, ry = max((x2 - x1) / 2, 1.0), max((y2 - y1) / 2, 1.0)
    r = np.sqrt(((xx - (x1 + x2) / 2) / rx) ** 2 + ((yy - (y1 + y2) / 2) / ry) ** 2)
    return np.clip((1.0 - r) / 0.25, 0.0, 1.0).astype(np.float32)   # 1 inside 0.75 r, linear fade to r = 1


def object_mask(crop_bgr: np.ndarray, box, iters: int = 5, lo: float = 0.10, hi: float = 0.80,
                feather_px: float = 1.0):
    """Returns (alpha float32 in [0,1], method, fg fraction of the box). box in crop pixel coordinates."""
    h, w = crop_bgr.shape[:2]
    x1, y1 = int(np.floor(box[0])), int(np.floor(box[1]))
    x2, y2 = int(np.ceil(box[2])), int(np.ceil(box[3]))
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    box_area = max((x2 - x1) * (y2 - y1), 1)
    m = np.full((h, w), cv2.GC_BGD, np.uint8)
    m[y1:y2, x1:x2] = cv2.GC_PR_FGD
    frac, method = 0.0, "grabcut"
    has_bg = (m == cv2.GC_BGD).any()
    if has_bg and x2 - x1 >= 3 and y2 - y1 >= 3:
        try:
            cv2.setRNGSeed(0)   # grabCut's GMM init uses OpenCV's RNG: keep crops reproducible
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            cv2.grabCut(crop_bgr, m, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
            fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
            if n > 1:
                big = st[1:, cv2.CC_STAT_AREA].max()
                keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(0.25 * big, 4)]
                fg = np.isin(lab, keep).astype(np.uint8)
            frac = float(fg[y1:y2, x1:x2].sum()) / box_area
        except cv2.error:
            fg, frac = None, 0.0
    else:
        fg = None
    if fg is None or not (lo <= frac <= hi):
        method = "ellipse_fallback"
        a = ellipse_alpha(h, w, box)
    else:
        a = fg.astype(np.float32)
        if feather_px > 0:
            a = cv2.GaussianBlur(a, (0, 0), feather_px)
    a[0, :] = a[-1, :] = 0.0
    a[:, 0] = a[:, -1] = 0.0
    return np.clip(a, 0, 1).astype(np.float32), method, frac


def _cut(rgb_bgr, W, H, box, margin, pad, feather_px, grows=(0.0, 0.2, 0.4)):
    """Crop window around box with margin, mask, trim to the mask bbox + pad. Returns dict or None.
    If grabCut keeps almost nothing (a tight or offset box puts object pixels in the background ring), retry
    with the box grown by each fraction in `grows` on every side before falling back to the ellipse."""
    for g in grows:
        bw0, bh0 = box[2] - box[0], box[3] - box[1]
        x1, y1 = max(box[0] - g * bw0, 0), max(box[1] - g * bh0, 0)
        x2, y2 = min(box[2] + g * bw0, W), min(box[3] + g * bh0, H)
        bw, bh = x2 - x1, y2 - y1
        mx, my = max(margin * bw, 4.0), max(margin * bh, 4.0)
        cx1, cy1 = int(max(np.floor(x1 - mx), 0)), int(max(np.floor(y1 - my), 0))
        cx2, cy2 = int(min(np.ceil(x2 + mx), W)), int(min(np.ceil(y2 + my), H))
        crop = rgb_bgr[cy1:cy2, cx1:cx2]
        a, method, frac = object_mask(crop, (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1), feather_px=feather_px)
        if method == "grabcut" or frac > 0.8:
            break
    if method == "ellipse_fallback":          # fall back on the ORIGINAL box, not a grown one
        bw, bh = box[2] - box[0], box[3] - box[1]
        mx, my = max(margin * bw, 4.0), max(margin * bh, 4.0)
        cx1, cy1 = int(max(np.floor(box[0] - mx), 0)), int(max(np.floor(box[1] - my), 0))
        cx2, cy2 = int(min(np.ceil(box[2] + mx), W)), int(min(np.ceil(box[3] + my), H))
        crop = rgb_bgr[cy1:cy2, cx1:cx2]
        a = ellipse_alpha(cy2 - cy1, cx2 - cx1, (box[0] - cx1, box[1] - cy1, box[2] - cx1, box[3] - cy1))
        a[0, :] = a[-1, :] = 0.0
        a[:, 0] = a[:, -1] = 0.0
    ys, xs = np.nonzero(a > 0.02)
    if len(xs) == 0:
        return None
    tx1, ty1 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    tx2, ty2 = min(xs.max() + 1 + pad, a.shape[1]), min(ys.max() + 1 + pad, a.shape[0])
    a, crop = a[ty1:ty2, tx1:tx2].copy(), crop[ty1:ty2, tx1:tx2]
    a[0, :] = a[-1, :] = 0.0
    a[:, 0] = a[:, -1] = 0.0
    rgba = np.dstack([crop, (a * 255).round().astype(np.uint8)])
    return dict(rgba=rgba, crop_x1=cx1 + tx1, crop_y1=cy1 + ty1, crop_x2=cx1 + tx2, crop_y2=cy1 + ty2,
                mask=method, fg_frac=round(frac, 3))


# ------------------------------------------------------------------ distractor proposals

def distractor_candidates(img_bgr: np.ndarray, person_boxes, size_range, scale: int = 4, max_aspect: float = 4.0,
                          z_thr: float = 3.0):
    """Salient non-person blobs: list of (score, (x1,y1,x2,y2)) in full-resolution pixels, best first.
    size_range = (min_long_side, max_long_side) in full-resolution pixels."""
    H, W = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (W // scale, H // scale), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = cv2.GaussianBlur(lab, (0, 0), 60.0 / scale)
    sal = np.linalg.norm(lab - bg, axis=2)
    z = (sal - sal.mean()) / (sal.std() + 1e-6)
    binm = (z > z_thr).astype(np.uint8)
    binm = cv2.morphologyEx(binm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labm, st, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    forb = []
    for (x1, y1, x2, y2, *_r) in person_boxes:       # person box grown by one box size on every side
        bw, bh = x2 - x1, y2 - y1
        forb.append((x1 - bw, y1 - bh, x2 + bw, y2 + bh))
    lo, hi = size_range
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        X1, Y1, X2, Y2 = x * scale, y * scale, (x + w) * scale, (y + h) * scale
        L, S = max(X2 - X1, Y2 - Y1), max(min(X2 - X1, Y2 - Y1), 1)
        if not (lo <= L <= hi) or L / S > max_aspect or area < 0.15 * w * h:
            continue
        if X1 < 2 * scale or Y1 < 2 * scale or X2 > W - 2 * scale or Y2 > H - 2 * scale:
            continue
        if any(X1 < f[2] and X2 > f[0] and Y1 < f[3] and Y2 > f[1] for f in forb):
            continue
        out.append((float(sal[labm == i].mean()), (float(X1), float(Y1), float(X2), float(Y2))))
    out.sort(key=lambda t: -t[0])
    kept = []                                         # no two candidates overlapping each other
    for s, b in out:
        if all(not (b[0] < k[2] and b[2] > k[0] and b[1] < k[3] and b[3] > k[1]) for _, k in kept):
            kept.append((s, b))
    return kept


# ------------------------------------------------------------------ main extraction

def _write_index(path: Path, cols, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader(); wr.writerows(rows)


def extract(voc: Path, splits_path: Path, out: Path, margin: float = 0.25, feather_px: float = 1.0,
            min_box_px: int = 8, classes=None, n_distractors: int = 200, per_photo: int = 4, pad: int = 2,
            what=("person", "distractor")):
    """Returns (n_person, n_distractor)."""
    voc, out = Path(voc), Path(out)
    items = croppool_items(voc, splits_path, classes)
    pdir, ddir = out / "person", out / "distractor"
    prow, cands = [], []
    sizes = [max(b[2] - b[0], b[3] - b[1]) for *_x, boxes in items for b in boxes]
    size_range = (np.percentile(sizes, 5), np.percentile(sizes, 95)) if sizes else (16, 128)
    if "person" in what:
        pdir.mkdir(parents=True, exist_ok=True)
        for old in pdir.glob("*.png"):
            old.unlink()
    if "distractor" in what:
        ddir.mkdir(parents=True, exist_ok=True)
        for old in ddir.glob("*.png"):
            old.unlink()
    for stem, img_p, _xml, boxes in items:
        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        if "person" in what:
            for (x1, y1, x2, y2, label, k) in boxes:
                x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
                if x2 - x1 < min_box_px or y2 - y1 < min_box_px:
                    continue
                c = _cut(img, W, H, (x1, y1, x2, y2), margin, pad, feather_px)
                if c is None:
                    continue
                name = f"{stem}_{k}.png"
                cv2.imwrite(str(pdir / name), c.pop("rgba"))
                prow.append(dict(crop_file=name, source_stem=stem, obj_idx=k, label=label, x1=round(x1, 1),
                                 y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1), box_w=round(x2 - x1, 1),
                                 box_h=round(y2 - y1, 1), img_w=W, img_h=H, **c))
        if "distractor" in what and boxes:            # only photos with labelled people (see docstring)
            for j, (s, b) in enumerate(distractor_candidates(img, boxes, size_range)[:per_photo]):
                c = _cut(img, W, H, b, margin, pad, feather_px)
                if c is not None and c["mask"] == "grabcut":   # an object grabCut cannot separate is skipped
                    cands.append((s, stem, j, b, W, H, c))
    if "person" in what:
        _write_index(pdir / "index.csv", PERSON_COLS, prow)
    drow = []
    if "distractor" in what:
        cands.sort(key=lambda t: (-t[0], t[1], t[2]))
        for s, stem, j, (x1, y1, x2, y2), W, H, c in sorted(cands[:n_distractors], key=lambda t: (t[1], t[2])):
            name = f"{stem}_d{j}.png"
            cv2.imwrite(str(ddir / name), c.pop("rgba"))
            drow.append(dict(crop_file=name, source_stem=stem, obj_idx=j, label="distractor", x1=x1, y1=y1,
                             x2=x2, y2=y2, box_w=x2 - x1, box_h=y2 - y1, img_w=W, img_h=H,
                             saliency=round(s, 2), **c))
        _write_index(ddir / "index.csv", DIST_COLS, drow)
    return len(prow), len(drow)


# ------------------------------------------------------------------ QA sheet

def qa_sheet(crop_dir: Path, out_png: Path, n: int = 24, cell: int = 96, linz: Path | None = None, seed: int = 0):
    """Grid of n crops; each cell pair = crop on flat grey | crop on a LINZ patch (or noise if LINZ missing)."""
    files = sorted(Path(crop_dir).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no crops in {crop_dir}")
    rng = np.random.default_rng(seed)
    files = [files[i] for i in sorted(rng.choice(len(files), min(n, len(files)), replace=False))]
    tex = None
    if linz is not None and Path(linz).is_file():
        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
        tex = cv2.imread(str(linz), cv2.IMREAD_COLOR)
    cols = 6
    rows = int(np.ceil(len(files) / cols))
    sheet = np.full((rows * cell, cols * 2 * cell, 3), 40, np.uint8)
    for i, f in enumerate(files):
        rgba = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        h, w = rgba.shape[:2]
        k = (cell - 8) / max(h, w)
        rgba = cv2.resize(rgba, (max(int(w * k), 1), max(int(h * k), 1)), interpolation=cv2.INTER_NEAREST)
        a = rgba[..., 3:4].astype(np.float32) / 255
        for j in range(2):
            if j == 0:
                bg = np.full((cell, cell, 3), 128, np.uint8)
            elif tex is not None:
                y0, x0 = int(rng.integers(0, tex.shape[0] - cell // 2)), int(rng.integers(0, tex.shape[1] - cell // 2))
                bg = cv2.resize(tex[y0:y0 + cell // 2, x0:x0 + cell // 2], (cell, cell), interpolation=cv2.INTER_CUBIC)
            else:
                bg = rng.integers(60, 160, (cell, cell, 3), dtype=np.uint8)
            hh, ww = rgba.shape[:2]
            oy, ox = (cell - hh) // 2, (cell - ww) // 2
            roi = bg[oy:oy + hh, ox:ox + ww].astype(np.float32)
            bg[oy:oy + hh, ox:ox + ww] = (a * rgba[..., :3] + (1 - a) * roi).astype(np.uint8)
            r, c = divmod(i, cols)
            sheet[r * cell:(r + 1) * cell, (2 * c + j) * cell:(2 * c + j + 1) * cell] = bg
        cv2.rectangle(sheet, ((2 * (i % cols)) * cell, (i // cols) * cell),
                      ((2 * (i % cols) + 2) * cell - 1, (i // cols + 1) * cell - 1), (0, 0, 0), 1)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    return out_png


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--voc", required=True, type=Path)
    ap.add_argument("--splits", default=Path("data/heridal_yolo/splits.json"), type=Path)
    ap.add_argument("--out", default=Path("data/crops"), type=Path)
    ap.add_argument("--margin", type=float, default=0.25, help="grabCut background margin, fraction of box size")
    ap.add_argument("--feather-px", type=float, default=1.0, help="Gaussian sigma of the mask edge (px)")
    ap.add_argument("--min-box", type=int, default=8)
    ap.add_argument("--classes", nargs="*", default=None, help="VOC object names to keep (default: all)")
    ap.add_argument("--n-distractors", type=int, default=200)
    ap.add_argument("--per-photo", type=int, default=4, help="max distractors per photo")
    ap.add_argument("--what", nargs="+", default=["person", "distractor"], choices=["person", "distractor"])
    ap.add_argument("--qa", action="store_true", help="write qa_person.png / qa_distractor.png under --out")
    a = ap.parse_args(argv)
    np_, nd = extract(a.voc, a.splits, a.out, a.margin, a.feather_px, a.min_box, a.classes, a.n_distractors,
                      a.per_photo, what=tuple(a.what))
    print(f"wrote {np_} person crops to {a.out / 'person'} and {nd} distractor crops to {a.out / 'distractor'}")
    if a.qa:
        linz = Path(__file__).resolve().parents[1] / "data" / "linz" / "BJ39_1000_3512.tiff"
        for kind in a.what:
            p = qa_sheet(a.out / kind, a.out / f"qa_{kind}.png", linz=linz)
            print("QA sheet:", p.resolve())


if __name__ == "__main__":
    sys.exit(main())
