"""Prepare HERIDAL (Zenodo 5662351 VOC copy) for YOLO training: VOC -> YOLO, then native-resolution tiles.

Ported from spikes/perception/code/heridal_prep.py. Adds a held-out "croppool" split (photos the
detector never trains on; the simulator pastes people only from these) and writes splits.json.
Step `convert` was UNTESTED on the real Zenodo archive (not reachable from the research
container); it assumes the standard VOC layout (Annotations/*.xml, JPEGImages/*.jpg,
ImageSets/Main/{trainval,test}.txt). Step `tile` was tested on 3 HERIDAL test images only to check the
code (those tiles were deleted; never train on test).

  python -I heridal_prep.py convert --voc ROOT --out data/heridal_yolo --val-frac 0.1 --seed 7
  python -I heridal_prep.py tile --split-dir data/heridal_yolo/train --out data/heridal_tiles/train \
      --tile 640 --overlap 0.2 --neg-frac 0.25 --seed 7

Images without any labelled person are skipped in `convert` (the Zenodo copy reportedly has ~560
train/val photos with empty annotation stubs, some showing unlabelled people; see report).
"""
import argparse, random, xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image


def convert(a):
    root, out = Path(a.voc), Path(a.out)
    ids = lambda s: [l.strip() for l in (root / "ImageSets/Main" / f"{s}.txt").read_text().split() if l.strip()]
    trainval, test = ids("trainval"), ids("test")
    rng = random.Random(a.seed); tv = sorted(trainval); rng.shuffle(tv)
    nval = int(len(tv) * a.val_frac); ncrop = int(len(tv) * a.crop_frac)
    splits = {"val": tv[:nval], "croppool": tv[nval:nval + ncrop], "train": tv[nval + ncrop:], "test": test}
    import json
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps({k: sorted(v) for k, v in splits.items()}, indent=1))
    print({k: len(v) for k, v in splits.items()}, "(before dropping unlabelled photos)")
    for name, lst in splits.items():
        (out / name / "images").mkdir(parents=True, exist_ok=True); (out / name / "labels").mkdir(parents=True, exist_ok=True)
        kept = boxes = 0
        for i in lst:
            x = ET.parse(root / "Annotations" / f"{i}.xml").getroot()
            img = root / "JPEGImages" / f"{i}.jpg"
            W, H = Image.open(img).size  # trust the pixels, not the XML <size>
            rows = []
            for o in x.iter("object"):
                b = o.find("bndbox"); x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
                rows.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            if not rows and name != "test":
                continue
            dst = out / name / "images" / img.name
            if not dst.exists():
                dst.hardlink_to(img) if hasattr(dst, "hardlink_to") else dst.symlink_to(img)
            (out / name / "labels" / f"{i}.txt").write_text("\n".join(rows) + "\n")
            kept += 1; boxes += len(rows)
        print(f"{name}: {kept} images, {boxes} boxes")


def tile(a):
    sd, out = Path(a.split_dir), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True); (out / "labels").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed); T = a.tile; step = int(T * (1 - a.overlap)); npos = nneg = 0
    for img in sorted((sd / "images").glob("*.jpg")):
        im = Image.open(img).convert("RGB"); W, H = im.size
        boxes = []
        lf = sd / "labels" / f"{img.stem}.txt"
        for l in (lf.read_text().split("\n") if lf.exists() else []):
            p = l.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                boxes.append(((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H))
        xs = list(range(0, max(W - T, 0) + 1, step)); ys = list(range(0, max(H - T, 0) + 1, step))
        if xs[-1] + T < W: xs.append(W - T)
        if ys[-1] + T < H: ys.append(H - T)
        for ty in ys:
            for tx in xs:
                rows, partial = [], []
                for (x1, y1, x2, y2) in boxes:
                    ix1, iy1, ix2, iy2 = max(x1, tx), max(y1, ty), min(x2, tx + T), min(y2, ty + T)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    frac = (ix2 - ix1) * (iy2 - iy1) / ((x2 - x1) * (y2 - y1))
                    if frac >= 0.5 and (ix2 - ix1) >= 8 and (iy2 - iy1) >= 8:
                        rows.append(f"0 {((ix1 + ix2) / 2 - tx) / T:.6f} {((iy1 + iy2) / 2 - ty) / T:.6f} {(ix2 - ix1) / T:.6f} {(iy2 - iy1) / T:.6f}")
                    else:
                        partial.append((ix1 - tx, iy1 - ty, ix2 - tx, iy2 - ty))
                if not rows and rng.random() > a.neg_frac:
                    continue
                crop = im.crop((tx, ty, tx + T, ty + T))
                if partial:  # black out people cut by the tile edge so they are not learned as background
                    from PIL import ImageDraw
                    d = ImageDraw.Draw(crop)
                    for r in partial:
                        d.rectangle(r, fill=(0, 0, 0))
                name = f"{img.stem}_{tx}_{ty}"
                crop.save(out / "images" / f"{name}.jpg", quality=95)
                (out / "labels" / f"{name}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
                npos += bool(rows); nneg += not rows
    print(f"tiles: {npos} with people, {nneg} empty")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert"); c.add_argument("--voc", required=True); c.add_argument("--out", required=True)
    c.add_argument("--val-frac", type=float, default=0.1); c.add_argument("--crop-frac", type=float, default=0.1); c.add_argument("--seed", type=int, default=7)
    t = sub.add_parser("tile"); t.add_argument("--split-dir", required=True); t.add_argument("--out", required=True)
    t.add_argument("--tile", type=int, default=640); t.add_argument("--overlap", type=float, default=0.2)
    t.add_argument("--neg-frac", type=float, default=0.25); t.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(); convert(a) if a.cmd == "convert" else tile(a)
