"""training/extract_crops.py on a tiny synthetic VOC sample: person-tight masks, distractors, test-split refusal."""
import csv
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("extract_crops", ROOT / "training" / "extract_crops.py")
ec = importlib.util.module_from_spec(spec); spec.loader.exec_module(ec)

XML = """<annotation><filename>{stem}.jpg</filename><size><width>800</width><height>600</height><depth>3</depth></size>
{objs}</annotation>"""
OBJ = "<object><name>person</name><bndbox><xmin>{}</xmin><ymin>{}</ymin><xmax>{}</xmax><ymax>{}</ymax></bndbox></object>"

# person = a red ellipse (axes a x b) inside its box; boxes are the ellipse's bounding box + 25% slack
PERSONS = {"a": [(200, 200, 30, 12, 20.0), (600, 420, 20, 9, 70.0)], "b": [(150, 450, 40, 14, -35.0)],
           "c": [(400, 300, 25, 10, 0.0)]}
BLOBS = {"a": [(620, 120, 28), (120, 520, 26), (200, 250, 25)],     # 3rd one is inside the person margin
         "b": [(600, 200, 27)], "c": [(650, 150, 28)]}               # c is a TEST photo: never read


def _box(cx, cy, a, b, ang):
    pts = cv2.ellipse2Poly((cx, cy), (a, b), int(ang), 0, 360, 5)
    x1, y1 = pts.min(0); x2, y2 = pts.max(0)
    sx, sy = 0.25 * (x2 - x1) / 2, 0.25 * (y2 - y1) / 2
    return (int(x1 - sx), int(y1 - sy), int(x2 + sx), int(y2 + sy))


def _voc(tmp, layout="standard"):
    voc = tmp / "voc"
    ann, img = (voc / "Annotations", voc / "JPEGImages") if layout == "standard" else (voc / "trainval" / "labels", voc / "trainval" / "images")
    ann.mkdir(parents=True); img.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for stem in ("a", "b", "c"):
        im = np.clip(rng.normal(120, 6, (600, 800, 3)), 0, 255).astype(np.uint8)
        im = cv2.GaussianBlur(im, (0, 0), 1.0)
        for cx, cy, r in BLOBS[stem]:
            cv2.circle(im, (cx, cy), r, (230, 230, 240), -1)
        objs = []
        for cx, cy, a, b, ang in PERSONS[stem]:
            cv2.ellipse(im, (cx, cy), (a, b), ang, 0, 360, (30, 30, 210), -1)
            objs.append(OBJ.format(*_box(cx, cy, a, b, ang)))
        if stem == "a":
            objs.append(OBJ.format(795, 595, 800, 600))                  # 5x5 px box: skipped (< min box)
        cv2.imwrite(str(img / f"{stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 97])
        (ann / f"{stem}.xml").write_text(XML.format(stem=stem, objs="".join(objs)))
    splits = tmp / "splits.json"
    splits.write_text(json.dumps({"train": [], "val": [], "croppool": ["a", "b"], "test": ["c"]}))
    return voc, splits


@pytest.mark.parametrize("layout", ["standard", "other"])
def test_person_crops_are_person_tight(tmp_path, layout):
    voc, splits = _voc(tmp_path, layout)
    out = tmp_path / "crops"
    n_p, _ = ec.extract(voc, splits, out, what=("person",))
    assert n_p == 3
    rows = list(csv.DictReader(open(out / "person" / "index.csv")))
    assert sorted(r["crop_file"] for r in rows) == ["a_0.png", "a_1.png", "b_0.png"]     # flat, bare names
    assert sorted(p.name for p in (out / "person").glob("*.png")) == ["a_0.png", "a_1.png", "b_0.png"]
    for r in rows:
        assert r["mask"] == "grabcut" and 0.2 < float(r["fg_frac"]) < 0.8, r
        rgba = cv2.imread(str(out / "person" / r["crop_file"]), cv2.IMREAD_UNCHANGED)
        bgr, a = rgba[..., :3].astype(int), rgba[..., 3]
        red = (bgr[..., 2] > 150) & (bgr[..., 0] < 90)
        bg = (np.abs(bgr - 120).max(-1) < 30)
        assert a[red].mean() > 200                       # the person is opaque ...
        assert a[bg].mean() < 25                         # ... its original ground is not (no square patch)
        assert a[0].max() == 0 and a[-1].max() == 0 and a[:, 0].max() == 0 and a[:, -1].max() == 0
        ys, xs = np.nonzero(red)                         # trimmed to the object: pad 2 + feather tail ~3 px a side (margin was ~17 px a side)
        assert rgba.shape[0] - (ys.max() - ys.min() + 1) <= 12 and rgba.shape[1] - (xs.max() - xs.min() + 1) <= 12
        mid = (a > 20) & (a < 235)                       # soft edge is thin (1-2 px feather)
        assert mid.sum() < 0.6 * (a >= 235).sum()


def test_ellipse_fallback_when_grabcut_out_of_range():
    crop = np.full((40, 30, 3), 120, np.uint8)
    cv2.ellipse(crop, (15, 20), (8, 14), 0, 0, 360, (30, 30, 210), -1)
    a, method, frac = ec.object_mask(crop, (5, 5, 25, 35), lo=0.10, hi=0.01)     # force out-of-range
    assert method == "ellipse_fallback" and a[20, 15] == 1.0 and a[2, 2] == 0.0
    a, method, frac = ec.object_mask(crop, (5, 5, 25, 35))
    assert method == "grabcut" and 0.3 < frac < 0.8


def test_distractors_from_croppool_away_from_people(tmp_path):
    voc, splits = _voc(tmp_path)
    out = tmp_path / "crops"
    n_p, n_d = ec.extract(voc, splits, out, n_distractors=10)
    rows = list(csv.DictReader(open(out / "distractor" / "index.csv")))
    assert n_d == len(rows) == 3                         # a: 2 far blobs, b: 1; the near one and test photo c: none
    assert {r["source_stem"] for r in rows} == {"a", "b"}
    pboxes = {}
    for stem, ps in PERSONS.items():
        pboxes[stem] = [_box(*p) for p in ps]
    for r in rows:
        x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        for (px1, py1, px2, py2) in pboxes[r["source_stem"]]:
            bw, bh = px2 - px1, py2 - py1
            assert not (x1 < px2 + bw and x2 > px1 - bw and y1 < py2 + bh and y2 > py1 - bh)
        rgba = cv2.imread(str(out / "distractor" / r["crop_file"]), cv2.IMREAD_UNCHANGED)
        a = rgba[..., 3]
        assert r["mask"] == "grabcut" and a[0].max() == 0 and a[rgba.shape[0] // 2, rgba.shape[1] // 2] > 200
        L = max(rgba.shape[:2])
        assert 40 <= L <= 70                             # blob diameter ~52-56 px (+ pad)
    assert all(r["crop_file"].startswith(("a_d", "b_d")) for r in rows)


def test_qa_sheet(tmp_path):
    voc, splits = _voc(tmp_path)
    out = tmp_path / "crops"
    ec.extract(voc, splits, out, what=("person",))
    p = ec.qa_sheet(out / "person", out / "qa_person.png", n=24, cell=64)
    im = cv2.imread(str(p))
    assert im.shape == (64, 6 * 2 * 64, 3)               # 3 crops -> one row of 6 cell pairs


def test_refuses_test_split_overlap(tmp_path):
    voc, splits = _voc(tmp_path)
    s = json.loads(splits.read_text()); s["croppool"].append("c"); splits.write_text(json.dumps(s))
    with pytest.raises(ec.TestSplitError):
        ec.extract(voc, splits, tmp_path / "crops")
    assert not (tmp_path / "crops").exists()             # refused before writing anything


def test_refuses_voc_imagesets_test_list(tmp_path):
    voc, splits = _voc(tmp_path)
    (voc / "ImageSets" / "Main").mkdir(parents=True)
    (voc / "ImageSets" / "Main" / "test.txt").write_text("b\n")
    with pytest.raises(ec.TestSplitError):
        ec.extract(voc, splits, tmp_path / "crops")


def test_refuses_file_under_test_directory(tmp_path):
    voc, splits = _voc(tmp_path, layout="other")
    tdir = voc / "test" / "images"; tdir.mkdir(parents=True)
    (voc / "trainval" / "images" / "b.jpg").rename(tdir / "b.jpg")
    with pytest.raises(ec.TestSplitError):
        ec.extract(voc, splits, tmp_path / "crops")
