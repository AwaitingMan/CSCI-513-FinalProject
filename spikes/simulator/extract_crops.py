"""Extract person crops (RGBA, GrabCut alpha) from VisDrone2019-DET-val for compositing spike.
Usage: python -I extract_crops.py <visdrone_val_dir> <out_dir> [max_crops]
VisDrone annotation: left,top,w,h,score,category,truncation,occlusion ; category 1=pedestrian, 2=people
"""
import sys, os, glob
import numpy as np, cv2

src, out = sys.argv[1], sys.argv[2]
maxn = int(sys.argv[3]) if len(sys.argv) > 3 else 60
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
n = 0
for ann in sorted(glob.glob(os.path.join(src, "annotations", "*.txt"))):
    img = None
    for line in open(ann):
        v = [int(x) for x in line.strip().strip(",").split(",")[:8]]
        l, t, w, h, sc, cat, tr, occ = v
        if cat not in (1, 2) or tr != 0 or occ != 0 or h < 45 or w < 15:
            continue
        if img is None:
            img = cv2.imread(os.path.join(src, "images", os.path.basename(ann)[:-4] + ".jpg"))
        pad = 6
        H, W = img.shape[:2]
        x0, y0, x1, y1 = max(l - pad, 0), max(t - pad, 0), min(l + w + pad, W), min(t + h + pad, H)
        crop = img[y0:y1, x0:x1].copy()
        mask = np.zeros(crop.shape[:2], np.uint8)
        rect = (l - x0, t - y0, w, h)
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(crop, mask, rect, bg, fg, 3, cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            continue
        alpha = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
        if alpha.mean() < 255 * 0.15:
            continue
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
        rgba = np.dstack([crop, alpha])
        cv2.imwrite(os.path.join(out, f"person_{n:03d}.png"), rgba)
        n += 1
        if n >= maxn:
            break
    if n >= maxn:
        break
print("crops:", n)
