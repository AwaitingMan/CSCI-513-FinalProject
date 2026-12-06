from pathlib import Path

import numpy as np
import pytest

from swarm.interfaces import Detection, Frame
from swarm.perception.detector import DetectorConfig, OnnxDetector, box_anchor, letterbox, nms, tile_origins

DEV = Path(__file__).resolve().parents[1] / "perception" / "_dev"
DEV_MODEL = DEV / "yolo11n.onnx"
needs_model = pytest.mark.skipif(not DEV_MODEL.is_file(), reason="dev model not exported (see swarm/perception/bench.py)")


def test_tile_origins_cover_frame_with_overlap():
    assert tile_origins(1280, 640, 0.2) == [0, 320, 640]
    assert tile_origins(960, 640, 0.2) == [0, 320]
    assert tile_origins(500, 640, 0.2) == [0]
    for L in (641, 1000, 1280, 4000):
        o = tile_origins(L, 640, 0.2)
        assert o[0] == 0 and o[-1] == L - 640
        assert all(b - a <= 640 * 0.8 + 1 for a, b in zip(o, o[1:]))


def test_nms_suppresses_overlaps_and_ranks():
    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [0, 0, 5, 10]], float)
    s = np.array([0.9, 0.8, 0.7, 0.95])
    assert sorted(nms(b, s, 0.5).tolist()) == [0, 2, 3]          # box 3 IoU 0.5 with box 0: kept
    assert sorted(nms(b, s, 0.5, ios_thr=0.5).tolist()) == [2, 3]  # contained box suppresses by IoS
    # rank: a lower-score but untruncated box wins over a truncated one
    keep = nms(b[[0, 3]], s[[0, 3]], 0.5, ios_thr=0.5, rank=np.array([0, 1]))
    assert keep.tolist() == [0]


def test_letterbox_geometry():
    img = np.zeros((960, 1280, 3), np.uint8)
    out, r, (px, py) = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3) and r == 0.5 and px == 0 and py == 80


def test_box_anchor():
    d = Detection(0, 10, 20, 30, 60, 0.9)
    assert box_anchor(d) == (20, 40) and box_anchor(d, "bottom") == (20, 60)


@needs_model
def test_matches_ultralytics_on_sample_image():
    """Reference boxes are Ultralytics 8.4.194's own predict() on bus.jpg with the same ONNX file,
    imgsz 640, conf 0.25, iou 0.7, classes [0] (run once in .venv-train on 2026-12-05)."""
    import cv2
    assets = sorted((Path(__file__).resolve().parents[2] / ".venv-train" / "lib").glob(
        "python*/site-packages/ultralytics/assets/bus.jpg"))
    if not assets:
        pytest.skip("ultralytics sample image not available")
    det = OnnxDetector(DetectorConfig(str(DEV_MODEL), mode="letterbox", iou_threshold=0.7))
    got = det.detect(cv2.imread(str(assets[0])))
    ref = [(48.6, 398.0, 243.2, 904.6, 0.9021), (670.6, 392.6, 810.0, 879.6, 0.8494),
           (223.1, 405.6, 345.2, 859.7, 0.8339), (0.0, 550.3, 66.1, 871.7, 0.3965)]
    assert len(got) == len(ref)
    for d, r in zip(got, ref):
        assert np.allclose([d.x1, d.y1, d.x2, d.y2], r[:4], atol=0.15) and abs(d.score - r[4]) < 1e-3


@needs_model
def test_tiled_dev_frame_finds_seam_person_once_and_is_deterministic():
    from swarm.perception.bench import make_dev_frame
    try:
        frame, pasted = make_dev_frame()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    det = OnnxDetector(DetectorConfig(str(DEV_MODEL), mode="tiled"))
    a = det.detect(frame, 7)
    b = det.detect(frame, 7)
    assert a == b and all(d.frame_idx == 7 for d in a)
    seam = pasted[1]                                     # straddles the x = 640 tile seam
    hits = [d for d in a if d.x1 < seam[2] and d.x2 > seam[0] and d.y1 < seam[3] and d.y2 > seam[1]]
    assert len(hits) == 1                                # merged into one box, no truncated halves
    h = hits[0]
    assert h.x1 < 640 < h.x2 and (h.y2 - h.y1) > 0.8 * (seam[3] - seam[1])


@needs_model
def test_detect_frame_reads_image_path(tmp_path):
    import cv2
    img = np.full((960, 1280, 3), 127, np.uint8)
    p = tmp_path / "f.png"; cv2.imwrite(str(p), img)
    det = OnnxDetector(DetectorConfig(str(DEV_MODEL)))
    f = Frame("s0", 5, 5.0, str(p), 0, 0, 40, 0, 0, 0)
    assert det.detect_frame(f) == []                     # blank frame: no people
