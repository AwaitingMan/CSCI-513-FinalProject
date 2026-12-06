"""Crop pools pasted into the ground: persons (victims) and distractors (debris, clothing, tarps).

Real crops: a directory of PNGs, RGBA (alpha = mask) or RGB with a sibling `<stem>_mask.png`. Person crops must
come from HERIDAL images held out of detector training (a separate crop pool), never the T-PER-2 test split
(docs/PLAN.md section 2.1). Default directories: data/crops/person and data/crops/distractor.

If a directory is missing or empty, PLACEHOLDER crops are drawn procedurally (top-down lying person cartoons,
simple debris shapes) so the pipeline runs. They are NOT realistic, are flagged in meta.json and on stdout, and
no detector number may be reported on frames that use them.

Every crop is stored with its long side vertical (rows). For persons the head end is row 0 when known; real crops
of unknown orientation get a random yaw anyway.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from swarm.sim.imagery import REPO

DEFAULT_PERSON_DIR = REPO / "data" / "crops" / "person"
DEFAULT_DISTRACTOR_DIR = REPO / "data" / "crops" / "distractor"
N_PLACEHOLDER = 24


def _long_axis_vertical(rgba: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(rgba.transpose(1, 0, 2)) if rgba.shape[1] > rgba.shape[0] else rgba


def load_dir(d: Path) -> list:
    out = []
    for p in sorted(d.glob("*.png")):
        if p.stem.endswith("_mask"):
            continue
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        if im.shape[2] == 3:
            mp = p.with_name(p.stem + "_mask.png")
            if mp.exists():
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m is None or m.shape != im.shape[:2]:
                    continue
            else:
                m = np.full(im.shape[:2], 255, np.uint8)
            im = np.dstack([im, m])
        out.append(_long_axis_vertical(im[..., :4].astype(np.uint8)))
    return out


# ------------------------------------------------------------------ placeholders (clearly not real imagery)

SKIN = [(80, 110, 160), (90, 140, 200), (60, 85, 120), (120, 170, 225), (45, 60, 90)]          # BGR
CLOTH = [(40, 40, 200), (200, 80, 30), (30, 160, 230), (60, 120, 40), (200, 200, 200), (30, 30, 30),
         (140, 60, 140), (20, 100, 220), (120, 120, 60), (180, 140, 90)]


def _placeholder_person(rng: np.random.Generator) -> np.ndarray:
    s = 4                                            # draw at 4x, then downsample for anti-aliasing
    W, H = 48 * s, 72 * s
    bgr = np.zeros((H, W, 3), np.uint8)
    a = np.zeros((H, W), np.uint8)
    skin = SKIN[int(rng.integers(len(SKIN)))]
    shirt = CLOTH[int(rng.integers(len(CLOTH)))]
    pants = CLOTH[int(rng.integers(len(CLOTH)))]
    cx = W // 2

    def draw(fn, color, *args, **kw):
        fn(bgr, *args, color=color, **kw)
        fn(a, *args, color=255, **kw)

    spread = int(rng.integers(0, 10)) * s
    for side in (-1, 1):                              # legs
        draw(cv2.line, pants, (cx + side * 4 * s, 40 * s), (cx + side * (4 * s + spread), 66 * s), thickness=6 * s)
        draw(cv2.circle, (30, 30, 30), (cx + side * (4 * s + spread), 68 * s), 3 * s, thickness=-1)
    arms_out = rng.random() < 0.5
    for side in (-1, 1):                              # arms
        end = (cx + side * 20 * s, int(rng.uniform(12, 26)) * s) if arms_out else (cx + side * 10 * s, 40 * s)
        draw(cv2.line, shirt, (cx + side * 7 * s, 16 * s), end, thickness=4 * s)
        draw(cv2.circle, skin, end, 2 * s, thickness=-1)
    draw(cv2.ellipse, shirt, (cx, 28 * s), (9 * s, 14 * s), 0, 0, 360, thickness=-1)     # torso
    draw(cv2.circle, skin, (cx, 8 * s), 5 * s, thickness=-1)                             # head
    cv2.ellipse(bgr, (cx, 6 * s), (5 * s, 3 * s), 0, 180, 360, (25, 30, 40), -1)         # hair
    shade = rng.normal(0, 6, bgr.shape).astype(np.int16)
    bgr = np.clip(bgr.astype(np.int16) + shade, 0, 255).astype(np.uint8)
    rgba = np.dstack([bgr, a])
    return cv2.resize(rgba, (48, 72), interpolation=cv2.INTER_AREA)


def _placeholder_distractor(rng: np.random.Generator) -> np.ndarray:
    kind = int(rng.integers(5))
    W, H = 40, 72
    bgr = np.zeros((H, W, 3), np.uint8)
    a = np.zeros((H, W), np.uint8)
    col = CLOTH[int(rng.integers(len(CLOTH)))]
    if kind == 0:                                     # plank
        bgr[:, 12:28] = (40, 80, 120)
        a[:, 12:28] = 255
        bgr[:, 12:28] = np.clip(bgr[:, 12:28].astype(int) + rng.normal(0, 12, (H, 16, 1)), 0, 255)
    elif kind == 1:                                   # tarp, irregular quadrilateral
        pts = np.array([[rng.integers(0, 10), rng.integers(0, 10)], [rng.integers(30, 40), rng.integers(0, 12)],
                        [rng.integers(28, 40), rng.integers(60, 72)], [rng.integers(0, 12), rng.integers(58, 72)]], np.int32)
        cv2.fillPoly(bgr, [pts], col)
        cv2.fillPoly(a, [pts], 255)
        for _ in range(4):
            y = int(rng.integers(5, 67))
            cv2.line(bgr, (0, y), (W, y + int(rng.integers(-8, 8))), tuple(int(c * 0.7) for c in col), 1)
    elif kind == 2:                                   # tyre
        cv2.circle(bgr, (20, 36), 16, (25, 25, 25), 7)
        cv2.circle(a, (20, 36), 16, 255, 7)
    elif kind == 3:                                   # clothing pile / blob
        for _ in range(6):
            c = (int(rng.integers(8, 32)), int(rng.integers(10, 62)))
            ax = (int(rng.integers(5, 12)), int(rng.integers(5, 14)))
            ang = float(rng.uniform(0, 180))
            cc = CLOTH[int(rng.integers(len(CLOTH)))]
            cv2.ellipse(bgr, c, ax, ang, 0, 360, cc, -1)
            cv2.ellipse(a, c, ax, ang, 0, 360, 255, -1)
    else:                                             # corrugated sheet
        bgr[4:68, 4:36] = (150, 150, 150)
        a[4:68, 4:36] = 255
        bgr[4:68, 4:36:3] = (110, 110, 110)
    return np.dstack([bgr, a])


def load_pool(kind: str, directory: str | Path | None) -> tuple[list, dict]:
    d = Path(directory) if directory else (DEFAULT_PERSON_DIR if kind == "person" else DEFAULT_DISTRACTOR_DIR)
    crops = load_dir(d) if d.is_dir() else []
    if crops:
        return crops, {"kind": kind, "source": "directory", "dir": str(d), "n": len(crops), "placeholder": False}
    from swarm.sim.rng import stream
    rng = stream(1000 + (0 if kind == "person" else 1), "crops")   # fixed: same placeholders for every run
    fn = _placeholder_person if kind == "person" else _placeholder_distractor
    crops = [fn(rng) for _ in range(N_PLACEHOLDER)]
    return crops, {"kind": kind, "source": "PLACEHOLDER procedural cartoons (not real imagery)", "dir": str(d),
                   "n": len(crops), "placeholder": True}


def contact_sheet(crops: list, cols: int = 12, cell: int = 80) -> np.ndarray:
    rows = (len(crops) + cols - 1) // cols
    sheet = np.full((rows * cell, cols * cell, 3), 128, np.uint8)
    for i, c in enumerate(crops):
        h, w = c.shape[:2]
        s = (cell - 8) / max(h, w)
        cc = cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        al = cc[..., 3:4] / 255.0
        r0, c0 = (i // cols) * cell + 4, (i % cols) * cell + 4
        roi = sheet[r0:r0 + cc.shape[0], c0:c0 + cc.shape[1]]
        roi[:] = (cc[..., :3] * al + roi * (1 - al)).astype(np.uint8)
    return sheet
