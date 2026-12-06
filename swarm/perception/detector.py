"""ONNX Runtime (CPU) person detector for simulator frames. Runs in .venv: numpy + OpenCV + onnxruntime only.

Accepts any Ultralytics YOLO (v8/11) detection export: input (B,3,H,W) float RGB in [0,1], output
(B, 4+nc, N) with rows (cx, cy, w, h, class scores...). Works with both fixed-shape exports
(`yolo export format=onnx imgsz=640`, batch 1) and dynamic exports (`dynamic=True`).

Modes
  tiled     : slice the frame into tile_size squares at native scale with overlap (evenly spaced, SAHI-style),
              run every tile (batched when the model has a dynamic batch dim), map boxes back, merge with NMS.
              A 1280x960 frame with 640 tiles and overlap 0.2 gives 3 x 2 = 6 tiles. Native scale matters:
              the detector is trained on native-resolution 640 HERIDAL tiles (training/heridal_prep.py).
  letterbox : one pass on the whole frame letterboxed to input_size (Ultralytics LetterBox, pad 114).
              With a fixed 640 model this halves people in a 1280 px frame; with a dynamic model and
              input_size=1280 it is one native-scale pass (rect, padded only to stride 32).

Determinism (T-SIM-2): fixed intra-op thread count, sequential execution, output sorted by
(-score, y1, x1), boxes rounded to 1e-3 px and scores to 1e-6.
Never receives ground truth: input is pixels only (T-PER-1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from swarm.interfaces import Detection, Frame


@dataclass(frozen=True)
class DetectorConfig:
    model_path: str
    class_id: int = 0                  # COCO 'person' = 0; the HERIDAL single-class model also uses 0
    score_threshold: float = 0.25      # PLACEHOLDER: the final threshold is chosen on HERIDAL val, never test
    iou_threshold: float = 0.5         # NMS IoU, within a tile and for the cross-tile merge
    mode: str = "tiled"                # "tiled" | "letterbox"
    tile_size: int = 640
    tile_overlap: float = 0.2
    input_size: Optional[int] = None   # letterbox mode; default = model's fixed input size, else 640
    num_threads: int = 4               # target box is a 4-core CPU (T-SIM-1)
    max_detections: int = 300
    require_argmax: bool = True        # keep a box only if class_id is its best class (Ultralytics behaviour)
    merge_ios: float = 0.5             # cross-tile merge: also suppress if intersection / smaller area >= this
    edge_px: float = 2.0               # a box within this of an INTERNAL tile edge counts as truncated


# ------------------------------------------------------------------ helpers (pure numpy)

def letterbox(img: np.ndarray, new_hw: Tuple[int, int], color=(114, 114, 114)):
    """Ultralytics-style letterbox (centre padding). Returns (padded, scale, (pad_x, pad_y))."""
    h, w = img.shape[:2]
    r = min(new_hw[0] / h, new_hw[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_hw[1] - nw) / 2.0, (new_hw[0] - nh) / 2.0
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return out, r, (left, top)


def tile_origins(length: int, tile: int, overlap: float) -> List[int]:
    """Evenly spaced tile starts covering [0, length) with at least `overlap` fractional overlap."""
    if length <= tile:
        return [0]
    n = int(math.ceil((length - tile) / (tile * (1.0 - overlap)))) + 1
    return [int(round(v)) for v in np.linspace(0, length - tile, n)]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, ios_thr: Optional[float] = None,
        rank: Optional[np.ndarray] = None) -> np.ndarray:
    """Greedy NMS on (N,4) xyxy boxes. Returns kept indices in processing order.

    Processing order: ascending `rank` (if given) first, then descending score (stable on ties).
    A later box is suppressed if IoU > iou_thr, or (if ios_thr is set) intersection / smaller area >= ios_thr.
    """
    if len(boxes) == 0:
        return np.zeros(0, int)
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    keys = (y1, x1, -scores) if rank is None else (y1, x1, -scores, rank)
    order = np.lexsort(keys)
    keep = []
    while order.size:
        i = order[0]; keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(xx2 - xx1, 0) * np.maximum(yy2 - yy1, 0)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-12)
        drop = iou > iou_thr
        if ios_thr is not None:
            drop |= inter / np.maximum(np.minimum(areas[i], areas[rest]), 1e-12) >= ios_thr
        order = rest[~drop]
    return np.array(keep, int)


def _round_up(v: int, s: int = 32) -> int:
    return int(math.ceil(v / s) * s)


# ------------------------------------------------------------------ detector

class OnnxDetector:
    def __init__(self, cfg: DetectorConfig):
        import onnxruntime as ort   # local import keeps `import swarm.perception` light
        if not Path(cfg.model_path).is_file():
            raise FileNotFoundError(cfg.model_path)
        self.cfg = cfg
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(cfg.num_threads)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(cfg.model_path, sess_options=so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        b, _, h, w = inp.shape
        self.dynamic_batch = not isinstance(b, int)
        self.fixed_hw = (h, w) if isinstance(h, int) and isinstance(w, int) else None
        if cfg.mode not in ("tiled", "letterbox"):
            raise ValueError(f"unknown mode {cfg.mode!r}")

    # ---- public API
    def detect(self, image_bgr: np.ndarray, frame_idx: int = 0) -> List[Detection]:
        if image_bgr.ndim == 2:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        elif image_bgr.shape[2] == 4:
            image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
        if self.cfg.mode == "tiled":
            boxes, scores = self._detect_tiled(image_bgr)
        else:
            boxes, scores = self._detect_letterbox(image_bgr)
        return self._to_detections(boxes, scores, image_bgr.shape, frame_idx)

    def detect_frame(self, frame: Frame, image_bgr: Optional[np.ndarray] = None) -> List[Detection]:
        """Run on a Frame: the in-memory image if given, else frame.image_path."""
        if image_bgr is None:
            if frame.image_path is None:
                raise ValueError("frame has no image_path and no image was passed")
            image_bgr = cv2.imread(frame.image_path, cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(frame.image_path)
        return self.detect(image_bgr, frame.frame_idx)

    # ---- internals
    def _model_hw(self, want: int) -> Tuple[int, int]:
        return self.fixed_hw if self.fixed_hw else (want, want)

    def _run(self, batch: np.ndarray) -> np.ndarray:
        """batch (B,3,H,W) float32 -> (B, N, 4+nc)."""
        if self.dynamic_batch or len(batch) == 1:
            out = self.sess.run(None, {self.input_name: batch})[0]
        else:
            out = np.concatenate([self.sess.run(None, {self.input_name: batch[i:i + 1]})[0] for i in range(len(batch))])
        return out.transpose(0, 2, 1)

    @staticmethod
    def _blob(imgs: Sequence[np.ndarray]) -> np.ndarray:
        x = np.stack([im[:, :, ::-1] for im in imgs]).astype(np.float32) / 255.0   # BGR -> RGB
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2))

    def _decode(self, pred: np.ndarray):
        """pred (N, 4+nc) in model-input pixels -> xyxy boxes and scores for class_id above threshold."""
        cls = pred[:, 4:]
        s = cls[:, self.cfg.class_id]
        keep = s > self.cfg.score_threshold
        if self.cfg.require_argmax and cls.shape[1] > 1:
            keep &= cls.argmax(1) == self.cfg.class_id
        p, s = pred[keep], s[keep]
        b = np.c_[p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2]
        k = nms(b, s, self.cfg.iou_threshold)[: self.cfg.max_detections]
        return b[k], s[k]

    def _detect_tiled(self, img):
        H, W = img.shape[:2]
        T = self.cfg.tile_size
        mh, mw = self._model_hw(_round_up(T))
        tiles, metas = [], []
        for ty in tile_origins(H, T, self.cfg.tile_overlap):
            for tx in tile_origins(W, T, self.cfg.tile_overlap):
                crop = img[ty:ty + T, tx:tx + T]
                lb, r, (px, py) = letterbox(crop, (mh, mw))
                tiles.append(lb); metas.append((tx, ty, r, px, py))
        preds = self._run(self._blob(tiles))
        all_b, all_s, all_t = [], [], []
        e = self.cfg.edge_px
        for pred, (tx, ty, r, px, py) in zip(preds, metas):
            b, s = self._decode(pred)
            if len(b):
                b = (b - np.array([px, py, px, py])) / r + np.array([tx, ty, tx, ty])
                tw, th = min(T, W - tx), min(T, H - ty)
                # truncated = touches a tile edge that is not also a frame edge (the person continues outside)
                trunc = (((b[:, 0] <= tx + e) & (tx > 0)) | ((b[:, 1] <= ty + e) & (ty > 0))
                         | ((b[:, 2] >= tx + tw - e) & (tx + tw < W)) | ((b[:, 3] >= ty + th - e) & (ty + th < H)))
                all_b.append(b); all_s.append(s); all_t.append(trunc)
        if not all_b:
            return np.zeros((0, 4)), np.zeros(0)
        b, s, tr = np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_t)
        # cross-tile merge (SAHI-style): whole boxes win over boxes cut by a tile edge, then by score;
        # suppression by IoU or intersection-over-smaller. A cut box survives only if no tile saw it whole.
        k = nms(b, s, self.cfg.iou_threshold, self.cfg.merge_ios, rank=tr.astype(int))[: self.cfg.max_detections]
        return b[k], s[k]

    def _detect_letterbox(self, img):
        H, W = img.shape[:2]
        if self.fixed_hw:
            mh, mw = self.fixed_hw
        else:
            size = self.cfg.input_size or 640
            r = min(size / H, size / W)
            mh, mw = _round_up(int(round(H * r))), _round_up(int(round(W * r)))   # rect inference
        lb, r, (px, py) = letterbox(img, (mh, mw))
        b, s = self._decode(self._run(self._blob([lb]))[0])
        if len(b):
            b = (b - np.array([px, py, px, py])) / r
        return b, s

    def _to_detections(self, boxes, scores, shape, frame_idx) -> List[Detection]:
        H, W = shape[:2]
        if len(boxes) == 0:
            return []
        b = boxes.copy()
        b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, W); b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, H)
        b = np.round(b, 3); s = np.round(scores.astype(float), 6)
        order = np.lexsort((b[:, 0], b[:, 1], -s))
        return [Detection(frame_idx, float(b[i, 0]), float(b[i, 1]), float(b[i, 2]), float(b[i, 3]), float(s[i]))
                for i in order if b[i, 2] > b[i, 0] and b[i, 3] > b[i, 1]]


def box_anchor(d: Detection, anchor: str = "center") -> Tuple[float, float]:
    """Pixel used for geotagging. 'center' is right for a nadir camera; 'bottom' (bottom-centre) is the
    build plan's fallback for oblique views (risk 3)."""
    if anchor == "center":
        return 0.5 * (d.x1 + d.x2), 0.5 * (d.y1 + d.y2)
    if anchor == "bottom":
        return 0.5 * (d.x1 + d.x2), d.y2
    raise ValueError(anchor)
