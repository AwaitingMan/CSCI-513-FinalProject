"""Convert a VisDrone2019-DET split to single-class YOLO labels: pedestrian(1)+people(2) -> 0 'person'.

Ignored regions (0) and 'others' (11) are dropped, same as the Ultralytics VisDrone conversion.
Usage: python -I visdrone_to_person_yolo.py SPLIT_DIR   (writes SPLIT_DIR/labels_person)
"""
import sys
from pathlib import Path
from PIL import Image

d = Path(sys.argv[1]); out = d / "labels_person"; out.mkdir(exist_ok=True)
n = 0
for f in sorted((d / "annotations").glob("*.txt")):
    w, h = Image.open(d / "images" / (f.stem + ".jpg")).size
    lines = []
    for row in f.read_text().strip().splitlines():
        v = [int(x) for x in row.split(",")[:8]]
        x, y, bw, bh, score, cat = v[:6]
        if cat in (1, 2) and bw > 0 and bh > 0:
            lines.append(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    (out / f.name).write_text("\n".join(lines) + ("\n" if lines else ""))
    n += len(lines)
print(f"{d.name}: {n} person boxes")
