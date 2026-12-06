# 02 — Perception data, detectors and T-PER-2 feasibility

Research agent: perception data. Date: 2026-10-31. Scope: questions 1–3 of the perception brief, plus the
coordinator's follow-up (Mac M4 Pro / MPS training, real-world validity, license and domain detail).

Evidence labels used throughout:
- **VERIFIED**: I ran it in this container (command and output are in the scratchpad, paths below).
- **SOURCED**: read in a page or file whose URL is given (most from search results or raw GitHub files).
- **UNCERTAIN**: not confirmed, or sources disagree. Estimates are marked **ESTIMATE**.

Scratchpad root (abbreviated below as `$SP`):
`spikes/perception`

---

## 1. Recommendation (short)

| Decision | Recommendation | Why |
|---|---|---|
| Train / test dataset for T-PER-2 | **HERIDAL**, official split: 1,546 train/val photos, **101 test photos (337 people)**. Train only on train/val; report T-PER-2 on the 101 test photos. | It is a real SAR aerial person benchmark: nadir views of wilderness from 40–65 m, people about 60 px wide in 4000x3000 photos. It is CC BY 3.0 per two sources. The test split is downloadable here now (VERIFIED). A HERIDAL-trained YOLO11s scored **AP50 0.865** on that test split on this CPU (VERIFIED). |
| Backup / second real dataset | **VisDrone2019-DET**, classes pedestrian + people merged into "person". | Downloads here from GitHub release assets (VERIFIED). People are much smaller (median 17 px longest side on test-dev, VERIFIED) and the scenes are urban and oblique, so it is a harder, secondary check. The license is unclear (NC-SA per one source). |
| Person crops for compositing (sim) | Person crops cut from **HERIDAL train/val** photos only, never from the 101 test photos. | They are the same domain (nadir, wilderness, the right pixel scale). CC BY 3.0 allows derived crops with attribution. Taking crops from test photos would leak test data. |
| Ground textures (sim) | Person-free tiles from **HERIDAL train/val** first. **OpenAerialMap** (CC-BY 4.0, check each image's own metadata) or AIDER / xBD only if more variety is needed. | HERIDAL is already in the right domain and license. OAM, xBD and AIDER need extra domains, and xBD is non-commercial. |
| Detector | **Ultralytics YOLO11s** (or YOLO11n if CPU-only) fine-tuned on **native-resolution tiles** (1024 px, or 640 px), single class. | Stock COCO YOLO11n gets only AP50 0.20 even with slicing (VERIFIED). A fine-tuned YOLO11s on tiles gets 0.865 (VERIFIED, third-party weights). |
| Inference strategy | **SAHI sliced inference** (tile = training tile size, 0.2 overlap, NMS) on full-resolution frames. Pick the confidence threshold on **val** (max F1 or F2), never on test. | Shrinking a 4000 px photo to 640 px reduces people to about 10 px. Full-frame YOLO11n at 640 gets AP50 0.04 (VERIFIED). |
| Where to train | **Mac M4 Pro (MPS)** for the YOLO11s 1024-tile recipe. This 4-core CPU is only realistic for a YOLO11n 640-tile recipe (about 15 h, ESTIMATE). | Measured CPU training speed is below (VERIFIED). The Mac is the only practical route to the stronger recipe. |

**T-PER-2 verdict: realistic.** On this CPU, a HERIDAL-trained YOLO11s with SAHI scored AP50 0.865 on the
official 101-image test split. That is a reproduction of third-party weights, not our model, but it shows that the
0.50 bar has a large margin. Our own model still has to be trained, on the Mac or CPU, to satisfy the spirit of
T-PER-1/2. Training needs the full HERIDAL archive from **zenodo.org**, which is blocked in this container.

---

## 2. Dataset comparison

"Here?" = could I download it from this container. Image counts and licenses come from the cited sources and often
disagree between sources; disagreements are noted.

| Dataset | Content / view | Altitude | Size | Annotation | License / terms (class use? redistribute derived crops?) | Host(s) | Here? |
|---|---|---|---|---|---|---|---|
| **HERIDAL** | Wilderness SAR, people posed standing/sitting/lying, Croatia & BiH; mostly nadir | 40–65 m (SOURCED [S4],[S5]) | 1,647 photos = 1,546 train + 101 test; 3,229 people = 2,892 + 337 (SOURCED [S4],[S5]); the Zenodo copy has ~560 train/val photos with empty annotation stubs, 890 annotated train photos (SOURCED [S5]). Test: 101 photos, 337 boxes, 4000x3000 or 4000x2250 (VERIFIED) | VOC XML (Zenodo copy); YOLO txt (third-party test split) | **CC BY 3.0** per AIR README [S6] and Sightline README [S5]. Original IPSAR site terms **UNCERTAIN** (site unreachable for both of them and for me). Class use: yes. Redistribute crops: allowed under CC BY with attribution + note of changes. | zenodo.org record 5662351, 8.3 GB (SOURCED [S5],[S6]); original ipsar.fesb.unist.hr; **test split only** as GitHub release asset `Drivera0/sightline` `data-v1/heridal_test_split.zip` (499 MB, MD5 ad049654…, matches published MD5, VERIFIED) | **Test split: yes** (VERIFIED). Full set: **no** (zenodo.org blocked, VERIFIED 403) |
| **VisDrone2019-DET** | Urban/traffic drone images, oblique and nadir, 10 classes incl. pedestrian, people | various (UNCERTAIN) | 6,471 train / 548 val / 1,610 test-dev (SOURCED [S8]); val 13,969 and test-dev 27,382 person boxes after merging classes 1+2 (VERIFIED) | VisDrone CSV txt (x,y,w,h,score,cat,trunc,occ) | **Conflicting**: CC BY-NC-SA 3.0 per Voxel51 card, CC BY-SA 3.0 per an HF mirror, no license in the official README (VERIFIED: no license text in README; no LICENSE file). Class use: yes (non-commercial). Redistribute: avoid; ship a download script. | Official: Google Drive / Baidu (SOURCED [S9]); mirror: github.com/ultralytics/assets releases v0.0.0 | **Yes** val + test-dev (VERIFIED); train zip 1.44 GB is the same host (UNCERTAIN, not downloaded) |
| **SARD** | Actors simulating injured/exhausted people; roads, quarries, grass, forest; 6 posture classes | UNCERTAIN | 1,981 images from video frames (SOURCED [S10]) | LabelImg (VOC/YOLO) | Terms not found (**UNCERTAIN**). IEEE DataPort needs an account. Do not redistribute. | ieee-dataport.org (DOI 10.21227/ahxm-k331); third-party Kaggle/Roboflow copies | **No** (ieee-dataport.org, kaggle.com, roboflow 403, VERIFIED) |
| **TinyPerson** | Maritime/beach people, mostly < 20 px | far, varied | 1,610 images, 72,651 boxes (SOURCED [S11]); HF mirror 794/816 vs official 746/786 (disagreement) | JSON (COCO-like) | Code MIT (VERIFIED LICENSE). Data "released for research", no explicit data license (SOURCED [S11], **UNCERTAIN**). | vision.ucas.ac.cn, Google Drive, Baidu (SOURCED, raw README) | **No** |
| **WiSARD** | Wilderness SAR, visual + thermal, Washington State | UNCERTAIN | 26,862 visual + 29,989 thermal labelled; 15,453 pairs; 40.54 GB (SOURCED [S12]) | UNCERTAIN | **UNCERTAIN** (no license found) | sites.google.com/uw.edu/wisard (actual file host UNCERTAIN) | **No** (sites.google.com 403) |
| **SeaDronesSee** | Open-water swimmers, boats, buoys | 5–260 m (SOURCED [S13]) | >54k frames; detection v2: 14,227 RGB (8,930/1,547/3,750) vs older 5,630/859/1,796 (disagreement, SOURCED) | COCO JSON | **UNCERTAIN** | seadronessee.cs.uni-tuebingen.de | **No** (403) |
| **Okutama-Action** | 12 human actions, baseball field, 4K | varied (exact UNCERTAIN) | 43 sequences, 77,365 frames (SOURCED [S14]) | per-frame boxes + actions | **UNCERTAIN** (no LICENSE file, VERIFIED 404) | Dropbox (raw README) | **No** (dropbox.com 403) |
| **AU-AIR** | Low-altitude traffic surveillance; 8 traffic classes (person class UNCERTAIN) | low | 32,823 frames, 132,034 objects (SOURCED [S15]) | JSON | **UNCERTAIN** | bozcani.github.io (github.io 403) | **No** |
| **NOMAD** | Occluded people (walking, lying, hiding), 100 actors, 5 distances | 5 aerial distances | 42,825 frames from 5.4k video (SOURCED [S16]) | boxes + 10 visibility levels | **UNCERTAIN** (no LICENSE file, VERIFIED 404) | Google Drive (raw README) | **No** |
| **C2A** (Nihal et al.) | **Synthetic**: MPHB human poses pasted on AIDER disaster scenes | from AIDER | 10,215 images, >360k humans (SOURCED [S17]) | YOLO/COCO | **UNCERTAIN**; inherits AIDER/MPHB terms | Google Drive, Kaggle | **No** |
| **C2A-cluster v4** (Dantas et al., `AntonioDantas/cvit`) | **Synthetic** composites on flood/landslide scenes | 30–150 m backgrounds | 6,817 images, 174,295 boxes, in the git repo (SOURCED [S18]) | YOLO | **UNCERTAIN** (no LICENSE file found, VERIFIED 404) | github.com | Probably (git works); not cloned |
| **LaDD (Lacmus)** | Forest/field pedestrians for SAR | 50–100 m (SOURCED [S19]) | 1,365 images / 4,733 objects (one catalog; UNCERTAIN) | VOC | **GPL-3.0**, claimed to apply also to "ALL SOFTWARE products that use it" (SOURCED ladd-utils README). **Avoid**. | cloud.mail.ru | **No** (403) |
| **Stanford Drone (SDD)** | Campus pedestrians/cyclists, nadir video | ~campus | 60 videos, >11k agents (SOURCED [S20]) | pixel boxes per frame | **CC BY-NC-SA 3.0** (official page, SOURCED [S20]) | cvgl.stanford.edu | **No** (403) |
| Background: **AIDER** | Disaster aerial scenes (fire, flood, collapse, traffic), classification only | various | UNCERTAIN | image labels | Repo GPL-3.0 (VERIFIED LICENSE); data terms **UNCERTAIN** | zenodo.org record 3888300 | **No** |
| Background: **xBD / xView2** | Satellite pre/post-disaster, 1024x1024 | satellite | 22,068 images (SOURCED [S21]) | building polygons | **CC BY-NC-SA 4.0** (forum quote; 3.0 elsewhere; **UNCERTAIN**); registration required | xview2.org | **No** |
| Background: **OpenAerialMap** | Drone/aerial orthomosaics worldwide | various | large | none | **CC-BY 4.0** per OAM legal page, but some images carry conflicting metadata licenses; check each one (SOURCED [S22]) | openaerialmap.org, api.openaerialmap.org, oin-hotosm.s3.amazonaws.com | **No** (OAM 403; S3 host answers 403 to a bare HEAD, object GETs untested) |

### Domains the user must allow (per dataset)

| Need | Domain(s) |
|---|---|
| HERIDAL full (train/val) | `zenodo.org`. URL used by Sightline: `https://zenodo.org/api/records/5662351/files/heridal_keras_retinanet_voc.zip/content` (SOURCED [S5]). Not needed if training happens on the Mac, which has an unrestricted network. |
| HERIDAL original site (terms) | `ipsar.fesb.unist.hr` (did not resolve here) |
| VisDrone (official) | `drive.google.com` (+ likely `drive.usercontent.google.com`, UNCERTAIN) or `pan.baidu.com`. Not needed: the GitHub mirror works. |
| SARD | `ieee-dataport.org` (account), or `kaggle.com` / `universe.roboflow.com` for third-party copies |
| TinyPerson | `vision.ucas.ac.cn` or `drive.google.com` |
| WiSARD | `sites.google.com` (+ unknown file host) |
| SeaDronesSee | `seadronessee.cs.uni-tuebingen.de` |
| Okutama | `www.dropbox.com` (+ likely `dl.dropboxusercontent.com`, UNCERTAIN) |
| NOMAD, C2A | `drive.google.com` (C2A also `kaggle.com`) |
| LaDD | `cloud.mail.ru` |
| SDD | `cvgl.stanford.edu` |
| AIDER | `zenodo.org` |
| xBD | `xview2.org` |
| OpenAerialMap | `openaerialmap.org`, `api.openaerialmap.org`, `oin-hotosm.s3.amazonaws.com` |

---

## 3. Detectors and weights

| Detector / weights | License | Trained on | Where | Notes |
|---|---|---|---|---|
| Ultralytics YOLO11n / YOLO11s (COCO) | **AGPL-3.0** (VERIFIED LICENSE). Ultralytics treats trained weights as AGPL too (maintainer view, SOURCED [S23]). | COCO | github.com/ultralytics/assets releases (VERIFIED download) | Base for fine-tuning. Stock COCO person class is poor on HERIDAL (below). |
| **Sightline YOLO11s HERIDAL-tiles (weights-v2)**, ONNX export | AGPL-3.0 (ONNX metadata says so, VERIFIED; README [S5]) | HERIDAL 890 annotated train photos, 1024 tiles, 80 epochs | GitHub release `Drivera0/sightline` `model-onnx-v2/sightline-detector-v2.onnx`, SHA-256 matches the published hash (VERIFIED) | Reproduced AP50 0.865 here. Third-party model; the author discloses two model choices made with test scores in view (SOURCED [S5]). Use as a **reference baseline**, not as our T-PER-2 model. |
| C2A-cluster YOLO11x (`cvit` best.pt) | UNCERTAIN | synthetic C2A v4 | GitHub release `AntonioDantas/cvit v1.0` | 56.9 M params, too slow for CPU. **Not evaluated**: the .pt is a pickle from an unknown third party, and the safety policy blocked loading it. I deleted it. |
| EdgeYOLO (S/M/Tiny) VisDrone weights | Apache-2.0 (VERIFIED LICENSE) | VisDrone (all classes) | GitHub releases `LSH9832/edgeyolo` (SOURCED README) | Non-AGPL option; VisDrone val mAP50 40.8 (S, 640) per README. Not downloaded. |
| xuanandsix VisDrone-yolov8 | no LICENSE file found | VisDrone | Google Drive (blocked) | Published mAP50 table, see §5. |
| RT-DETR (lyuwenyu) | Apache-2.0 (VERIFIED LICENSE) | COCO | — | Transformer; heavier on CPU. An Ultralytics port exists (AGPL). Not measured. |
| YOLOX / MMDetection | Apache-2.0 (VERIFIED) | COCO | — | Non-AGPL alternatives if AGPL is a problem; need our own fine-tuning. |
| MultimediaTechLab/YOLO (YOLOv9 family) | MIT (VERIFIED) | COCO | — | Non-AGPL alternative. |
| torchvision Faster R-CNN | BSD-3-Clause (VERIFIED LICENSE) | COCO | — | Non-AGPL; slower on CPU (not measured). |
| **SAHI** (slicing tool) | MIT (VERIFIED LICENSE) | — | PyPI `sahi` | +6.8 / 5.1 / 5.3 AP on VisDrone at inference for FCOS/VFNet/TOOD (SOURCED [S24]). |

**AGPL note (not legal advice).** Ultralytics code is AGPL-3.0. Its maintainers state that trained weights and code
combined with them are AGPL works (SOURCED [S23]; others disagree). For a class project the simplest compliant path
is to publish the repo under AGPL-3.0 (or a compatible license) with source available. If the team does not want
AGPL, use YOLOX / MMDetection / MultimediaTechLab YOLO (Apache/MIT) with SAHI (MIT), which costs extra integration
time.

**CPU inference speed (VERIFIED, 4 vCPU Intel Xeon @ 2.10 GHz, torch 2.15.0, 4 threads):**

| Model / mode | Image | s / image |
|---|---|---|
| YOLO11n COCO, full frame, imgsz 640 | HERIDAL 4000x3000 | 0.095 mean |
| YOLO11n COCO, SAHI 640 slices, overlap 0.2 | HERIDAL 4000x3000 | 2.16 |
| YOLO11s HERIDAL (ONNX via onnxruntime), SAHI 1024 slices | HERIDAL 4000x3000 | 3.81 |
| YOLO11n COCO, full frame, imgsz 1280 | VisDrone ~1360x765 / 1920x1080 | 0.095 |

The sim will render smaller frames (for example 1024–2048 px at HERIDAL-like ground resolution). Expect roughly 0.2–1 s
per frame with YOLO11s on this CPU (**ESTIMATE**, from slice counts × measured per-slice cost). This matters for
the T-SIM-4 3-hour budget: run detection only on new frames or at a reduced rate.

---

## 4. Hands-on results (all VERIFIED)

### 4.1 Environment

- venv: a local venv (Python 3.12.3, created with `uv venv -p 3.12`)
- Packages: torch 2.15.0 (+cu132 wheel from PyPI, run on CPU), torchvision 0.29.2, ultralytics 8.4.194, sahi 0.12.8,
  pycocotools 2.0.11, onnxruntime 1.31.1, numpy 2.5.4, opencv-python 5.0.0.93. Full list: `$SP/pip_freeze.txt`.
- The PyPI torch wheel pulls ~3 GB of CUDA libraries; the venv is 5.8 GB. CPU-only wheels are on
  download.pytorch.org, which is blocked.

### 4.2 Data downloaded

```bash
# VisDrone (Ultralytics GitHub mirror)
curl -sSL -O https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip       # 81.6 MB
curl -sSL -O https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip  # 311 MB
python -I code/visdrone_to_person_yolo.py data/visdrone/VisDrone2019-DET-val       # 13,969 person boxes
python -I code/visdrone_to_person_yolo.py data/visdrone/VisDrone2019-DET-test-dev  # 27,382 person boxes
# HERIDAL official test split (third-party YOLO conversion of the Zenodo CC BY 3.0 copy)
curl -sSL -O https://github.com/Drivera0/sightline/releases/download/data-v1/heridal_test_split.zip
md5sum heridal_test_split.zip   # ad049654b80bf739e780ffbd9a52972d = published MD5
# -> 101 images, 337 boxes (= official count)
# HERIDAL-trained reference detector (ONNX, not pickle)
curl -sSL -O https://github.com/Drivera0/sightline/releases/download/model-onnx-v2/sightline-detector-v2.onnx
sha256sum   # 095fcc4340c0b9069e2706999e2cc360d7e973a189d4b722f8dd9143d91dcf88 = published hash
```

Person size (longest box side, VERIFIED): HERIDAL test p10/p50/p90 = 44 / 66 / 96 px, 0% under 16 px.
VisDrone val 12 / 25 / 47 px (21% < 16 px); VisDrone test-dev 7 / 17 / 46 px (47% < 16 px).

### 4.3 Evaluation

Script: `$SP/code/eval_person.py`. It computes AP50 two ways: (a) pycocotools `COCOeval` with `iouThrs=[0.5]`,
101-point interpolation, area "all", maxDets 1000; (b) an independent VOC all-point AP50 (greedy one-to-one matching
at IoU ≥ 0.5). It also reports precision/recall at a fixed threshold and at the best-F1 threshold. Detections are
kept down to conf 0.01.

Commands (run from `$SP`, with `YOLO_OFFLINE=1`; `P=.../venvs/perception/bin/python`):

```bash
H="--images data/heridal/test/images --labels data/heridal/test/labels"
$P -I code/eval_person.py --weights data/weights/yolo11n.pt $H --out runs/heridal_yolo11n_coco_full640 --mode full --imgsz 640 --classes 0
$P -I code/eval_person.py --weights data/weights/yolo11n.pt $H --out runs/heridal_yolo11n_coco_sahi640 --mode sahi --imgsz 640 --slice 640 --classes 0
$P -I code/eval_person.py --weights data/weights/sightline-detector-v2.onnx $H --out runs/heridal_sightline11s_onnx_sahi1024 --mode sahi --imgsz 1024 --slice 1024 --conf-report 0.29
$P -I code/eval_person.py --weights data/weights/yolo11n.pt --images data/visdrone/VisDrone2019-DET-test-dev/images \
   --labels data/visdrone/VisDrone2019-DET-test-dev/labels_person --out runs/visdrone_testdev300_yolo11n_coco_full1280 \
   --mode full --imgsz 1280 --classes 0 --limit 300
```

| Run | Test data | AP50 (pycocotools) | AP50 (VOC all-pt) | P / R @ thr | Best-F1 P / R (conf) | Max recall | s/img |
|---|---|---|---|---|---|---|---|
| YOLO11n COCO, full frame 640 | HERIDAL test, 101 img, 337 GT | 0.048 | 0.043 | 0.600 / 0.018 @0.25 | 0.208 / 0.107 (0.017) | 0.113 | 0.095 |
| YOLO11n COCO, SAHI 640 | HERIDAL test | 0.203 | 0.201 | 0.482 / 0.199 @0.25 | 0.327 / 0.264 (0.132) | 0.398 | 2.16 |
| **YOLO11s HERIDAL-tiles (Sightline ONNX), SAHI 1024** | HERIDAL test | **0.861** | **0.865** | **0.851 / 0.849 @0.29** | 0.871 / 0.840 (0.368) | 0.905 | 3.81 |
| YOLO11n COCO, full frame 1280 | VisDrone test-dev, first 300 img, 8,473 GT | 0.408 | 0.405 | 0.842 / 0.252 @0.25 | 0.585 / 0.381 (0.084) | 0.563 | 0.095 |

Notes:
- The 0.29 threshold is the one Sightline chose on its val split (SOURCED [S5]). I did not tune anything on test.
- My Sightline numbers (AP50 0.865, R 0.849) are close to its published 0.868 / 0.864 [S5]. The gap is likely the
  SAHI merge settings (I used plain NMS at IoU 0.5; Sightline uses its own merge). UNCERTAIN.
- The VisDrone row is a 300-image subset (the first 300 files of test-dev, sorted), with ignored regions dropped. It
  is not comparable to official VisDrone scoring.

Annotated PNGs (green = GT, red = prediction ≥ threshold, confidence printed):
- `$SP/runs/heridal_sightline11s_onnx_sahi1024/vis/` — 11 images, one per test site (BLI, BRA, BRK, BRS, CAB, CAP,
  GRO, MED, MOB, SB, TRS). `test_MED_0001.png` shows typical misses: dark clothing in shade.
- `$SP/runs/heridal_yolo11n_coco_sahi640/vis/` and `$SP/runs/heridal_yolo11n_coco_full640/vis/` — test_BLI_0001…0006.
- `$SP/runs/visdrone_testdev300_yolo11n_coco_full1280/vis/` — 6 images.
- Metrics JSON: `metrics.json` in each run folder. Logs: `$SP/runs_log.txt`, `$SP/runs_log_onnx.txt`.

### 4.4 Fine-tuning timing on this CPU

Script `$SP/code/time_finetune.py`: 1 epoch, no val, `single_cls=True`, 4 threads, 2 dataloader workers. Data is
96 VisDrone val images with person labels. This is a timing set only: the compute is set by `imgsz`, so it stands in
for HERIDAL tiles of the same size.

```bash
$P -I code/time_finetune.py --weights data/weights/yolo11n.pt --data data/ft_timing/data.yaml --imgsz 640  --batch 8 --out runs/ft_timing --name yolo11n_640_b8
$P -I code/time_finetune.py --weights data/weights/yolo11s.pt --data data/ft_timing/data.yaml --imgsz 640  --batch 8 --out runs/ft_timing --name yolo11s_640_b8
$P -I code/time_finetune.py --weights data/weights/yolo11s.pt --data data/ft_timing/data.yaml --imgsz 1024 --batch 4 --out runs/ft_timing --name yolo11s_1024_b4
```

| Config | Wall time incl. setup (96 imgs) | Training loop only | **s / training image (steady)** |
|---|---|---|---|
| YOLO11n, 640, batch 8 | 39.6 s | 17.9 s (12 it, 1.5 s/it) | **0.19** |
| YOLO11s, 640, batch 8 | 65.2 s | 38.8 s (12 it, 3.2 s/it) | **0.40** |
| YOLO11s, 1024, batch 4 | 173.7 s | 103 s (24 it, 4.3 s/it) | **1.07** |

Raw: `$SP/runs/ft_timing/timing.jsonl`, `$SP/ft_log.txt`.

**Extrapolation to HERIDAL (ESTIMATE).** Assumptions: about 800 annotated training photos after a 10% val split
(890 annotated per [S5]). My tiler on 3 test photos (code check only; tiles deleted) gave 1.5 positive 640-tiles per
person. A 4000x3000 photo gives 48 tiles at 640 or 20 at 1024 (overlap 0.2).
- YOLO11n, 640 tiles: about 4,000 positive + about 1,700 negative tiles (`--neg-frac 0.05`) ≈ 5,700 tiles. That is
  ≈ 18 min/epoch, so **≈ 15 h for 50 epochs** on this CPU. Feasible overnight. Accuracy unknown (UNCERTAIN).
- YOLO11s, 640 tiles: ≈ 38 min/epoch, so **≈ 32 h for 50 epochs**.
- YOLO11s, 1024 tiles (the recipe that gave 0.868): about 6,400 tiles ≈ 1.9 h/epoch, so **≈ 150 h for 80 epochs**.
  **Not feasible on this CPU.**
- Validation passes and the final test evaluation (101 photos × 2–4 s) add little.

---

## 5. Published numbers (for context, not comparable protocols)

| Dataset | Result | Source |
|---|---|---|
| HERIDAL test | Faster R-CNN P 67.3 / R 88.3 / AP 86.1; AIR (RetinaNet) P 90.1 / R 86.1 / AP 84.6; Two-stage multimodel CNN P 68.9 / R 94.7 | AIR README [S6] |
| HERIDAL test | Sightline YOLO11s tiles: P 0.802 / R 0.864 / AP50 0.868 (strict VOC); trained on whole photos at 1920 px: AP50 0.776; stock COCO YOLO11s at 1024: AP50 0.142 | Sightline README / scripts README [S5] |
| HERIDAL | mAP 95.11% claimed by Dousai & Lončarić (protocol not checked, UNCERTAIN) | search result [S4] |
| VisDrone val / test (all 10 classes) | YOLOv8s 640: mAP50 0.404 val / 0.32 test; YOLOv8s-P2 960: 0.531 / 0.437 | xuanandsix/VisDrone-yolov8 README [S25] |
| VisDrone val (all classes) | EdgeYOLO-S 640: mAP50 40.8 | edgeyolo README [S26] |
| VisDrone val, pedestrian | YOLOv8n AP50 31.2 (resolution not stated, UNCERTAIN) | MSAL-YOLO supplement via search [S27] |
| SARD | YOLOv8x mAP50-95 63.8% | SciTePress 2024 via search [S10] |
| C2A-cluster v4 (synthetic) | YOLO11n mAP50 0.844 on its own synthetic test split | cvit README [S18] |

Takeaway: on HERIDAL, every published fine-tuned detector is well above AP50 0.50. On VisDrone person classes,
small YOLOs at 640 sit around 0.3–0.4 AP50, so T-PER-2 would be at risk if VisDrone were the test set.

---

## 6. Feasibility: CPU vs Mac M4 Pro (MPS)

**What is known (SOURCED):**
- Ultralytics supports Apple-silicon training with `device="mps"`. It is not picked automatically, so pass it
  explicitly [S28].
- The `cvit` author evaluated a YOLO11 model with Ultralytics 8.4.157 / PyTorch 2.14 on an **Apple M4 (MPS)** [S18].
- Roboflow measured **M4 Pro inference** of yolov8n-640 at **92.6 FPS** [S29]. My CPU runs YOLO11n-640 at about 10.5
  FPS (0.095 s, VERIFIED). That suggests the Mac is roughly 5–10× faster for inference (different model version and
  pipeline, **ESTIMATE**).
- Known MPS issues in the Ultralytics tracker:
  - RAM/swap growth over epochs: #2172 (2023), #22621 (2025), #24065 (2026, "swap grows without bound… on large datasets").
  - NaN cls loss on MPS while CPU is fine: #9933.
  - Crash after the first epoch on an M2: #7554, classify task.
  Links in [S30].

**Mac estimate (ESTIMATE, not measured):** I found no published M4 Pro **training** throughput. Assuming MPS
training is 3–10× faster than this 4-vCPU container:
- YOLO11s 1024-tile recipe (≈150 h here): ≈ **15–50 h** on the Mac. Halve the epochs (40) or use patience early
  stopping to get ≈ 8–25 h.
- YOLO11n 640-tile recipe (≈15 h here): ≈ **1.5–5 h**.
- **Run the 1-epoch timing run below first** and set the epoch count from it, as Sightline did.

**Exact commands for the Mac** (Python 3.12, from a project folder containing `heridal_prep.py` and
`eval_person.py`, copied from `$SP/code/`):

```bash
python3.12 -m venv ~/venvs/sar && source ~/venvs/sar/bin/activate
pip install "ultralytics==8.4.194" "sahi==0.12.8" "pycocotools==2.0.11"     # torch for macOS (MPS) comes as a dependency

# 1. Data (Mac network, so zenodo.org is reachable). 8.3 GB; Zenodo may throttle (Sightline used aria2c -x 16).
curl -L -o heridal_keras_retinanet_voc.zip "https://zenodo.org/api/records/5662351/files/heridal_keras_retinanet_voc.zip/content"
mkdir -p data/heridal_raw && tar -xf heridal_keras_retinanet_voc.zip -C data/heridal_raw --exclude '__MACOSX/*'
#    Find the VOC root (folder with Annotations/, JPEGImages/, ImageSets/Main/) and check: 1,546 trainval / 101 test.
python heridal_prep.py convert --voc data/heridal_raw/<VOC_ROOT> --out data/heridal_yolo --val-frac 0.1 --seed 7
python heridal_prep.py tile --split-dir data/heridal_yolo/train --out data/heridal_tiles1024/train --tile 1024 --overlap 0.2 --neg-frac 0.25 --seed 7
python heridal_prep.py tile --split-dir data/heridal_yolo/val   --out data/heridal_tiles1024/val   --tile 1024 --overlap 0.2 --neg-frac 0.25 --seed 7
cat > data/heridal_tiles1024/data.yaml <<EOF
path: $(pwd)/data/heridal_tiles1024
train: train/images
val: val/images
names: {0: person}
EOF

# 2. Timing run (10% of tiles, 1 epoch) -> read s/it from the log, then pick epochs
yolo detect train model=yolo11s.pt data=data/heridal_tiles1024/data.yaml imgsz=1024 epochs=1 fraction=0.1 \
  batch=8 device=mps workers=4 single_cls=True plots=False project=runs name=timing_mps

# 3. Full run (augmentations follow Sightline's recipe [S5])
PYTORCH_ENABLE_MPS_FALLBACK=1 yolo detect train model=yolo11s.pt data=data/heridal_tiles1024/data.yaml \
  imgsz=1024 epochs=80 patience=15 batch=8 device=mps workers=4 single_cls=True seed=7 \
  degrees=180 flipud=0.5 fliplr=0.5 project=runs name=heridal_y11s_t1024

# 4. Pick the threshold on VAL full photos, then evaluate ONCE on the 101 TEST photos
python eval_person.py --weights runs/heridal_y11s_t1024/weights/best.pt --images data/heridal_yolo/val/images \
  --labels data/heridal_yolo/val/labels --out runs/val_eval --mode sahi --imgsz 1024 --slice 1024
python eval_person.py --weights runs/heridal_y11s_t1024/weights/best.pt --images data/heridal_yolo/test/images \
  --labels data/heridal_yolo/test/labels --out runs/test_eval --mode sahi --imgsz 1024 --slice 1024 --conf-report <VAL_BEST_F1_CONF>
```

Run `eval_person.py` on the Mac with SAHI `device="cpu"` as written, or change it to `"mps"`.

If MPS shows NaN losses (#9933) or memory growth (#24065): try a smaller `batch`, `workers=2`, or
`device=cpu`. The M4 Pro CPU is itself much faster than this container (UNCERTAIN by how much). Long runs survive a
crash with `yolo detect train resume model=runs/heridal_y11s_t1024/weights/last.pt`.

The CPU fallback recipe (this container or the Mac CPU) is the same with `--tile 640`, `imgsz=640`,
`model=yolo11n.pt`, `epochs=50`, `batch=16`, `device=cpu`.

`heridal_prep.py convert` is **untested on the real archive**. It assumes standard VOC layout; check the counts it
prints against 1,546 / 101 and fix paths if the Zenodo layout differs. The `tile` step was tested on 3 images.

---

## 7. Real-world validity and data hygiene

- The report's real-world proxy is **HERIDAL official test split, AP50 + precision + recall at the val-chosen
  threshold**, computed by `eval_person.py`. Sim-frame detection quality is reported separately and never replaces it.
- The 101 test photos must never be used for: training, threshold choice, sim backgrounds, or person crops for the
  sim. Use train/val only. This follows TARGETS rule 3.
- Sim rendering must match the training domain: nadir view, people about 40–100 px (HERIDAL p10–p90 is 44–96 px,
  VERIFIED). At 40–65 m altitude, HERIDAL's 4000 px frames give that scale. Choose the sim camera's resolution and
  FOV so people land in the same pixel range, or the detector will not transfer (UNCERTAIN how much it degrades;
  worth a sim-vs-real check).
- Licenses for the repo:
  - HERIDAL-derived crops and backgrounds may be committed under CC BY 3.0 with attribution ("Imagery from the HERIDAL
    dataset (Božić-Štulić, Marušić & Gotovac, IJCV 2019), VOC copy by Pyrrö (2021, Zenodo 5662351), CC BY 3.0;
    modified"). Even so, generating them from a downloaded copy keeps the repo small.
  - VisDrone-derived images: do not commit (NC-SA terms unclear).
  - Model weights trained with Ultralytics: treat as AGPL-3.0.

---

## 8. Risks

1. **zenodo.org is blocked here.** Full HERIDAL training must happen on the Mac or after allowing the domain. The
   third-party test-split zip is enough for evaluation only.
2. **Zenodo copy quirks** (SOURCED [S5]): ~560 train/val photos have empty annotation stubs, some showing unlabelled
   people. Drop them from training (as `convert` does) or they teach "person = background". Sightline also found a
   label-size bug in its own conversion of four MED test photos (fixed in the release I used).
3. **CPU-only training of the strong recipe is infeasible** (≈150 h estimate). The CPU recipe (YOLO11n, 640 tiles)
   has unmeasured accuracy.
4. **MPS instability** (memory growth, NaN loss), per open/closed Ultralytics issues.
5. **AGPL** obligations if Ultralytics is used.
6. **Sim-to-real gap**: composited people on real backgrounds may be easier or harder than real ones. T-PER-2 is
   protected because it is measured on real HERIDAL test photos, but sim detection rates feed T-COORD-1.
7. **Single test set of 101 photos / 337 people** gives wide confidence intervals (not computed; a bootstrap over
   images would quantify it).
8. Disk: this venv is 5.8 GB (CUDA wheels) and the container had ≈10 GB free at the end.

## 9. Open questions

1. Will the team allow `zenodo.org` here, or do all training on the Mac? (Evaluation works here either way.)
2. Is AGPL-3.0 acceptable for the project repo? If not, switch to YOLOX / MMDetection / MultimediaTechLab YOLO + SAHI.
3. Should the Sightline ONNX model be cited as an external reference baseline in the report? It is AGPL and was
   chosen partly with test scores in view.
4. HERIDAL original license page (ipsar.fesb.unist.hr) is unverified; someone with network access should check it.
5. Sim camera spec: the target person size in pixels must be agreed with the simulator agent (see §7).

## 10. Artifacts (absolute paths)

- Code: `spikes/perception/code/` (`eval_person.py`, `heridal_prep.py`, `time_finetune.py`, `visdrone_to_person_yolo.py`)
- Results: `.../spikes/perception/runs/*/metrics.json`, `.../runs/*/vis/*.png`, `.../runs/ft_timing/timing.jsonl`
- Logs: `.../spikes/perception/runs_log.txt`, `runs_log_onnx.txt`, `ft_log.txt`, `install.log`, `pip_freeze.txt`
- Data: `.../spikes/perception/data/heridal/test/` (101 images + YOLO labels), `.../data/visdrone/` (val, test-dev + `labels_person/`), `.../data/weights/` (yolo11n.pt, yolo11s.pt, sightline-detector-v2.onnx, sightline_detector_metrics.json)

## 11. Sources

- [S4] HERIDAL descriptions (search results): https://arxiv.org/pdf/2111.09406 ; https://link.springer.com/doi/10.1007/s11263-019-01177-1 ; https://www.bib.irb.hr/994954 ; https://www.mdpi.com/2072-4292/12/20/3295
- [S5] Sightline repo (README, scripts/README.md, docs/LANE_A_ML.md, release assets): https://github.com/Drivera0/sightline ; https://raw.githubusercontent.com/Drivera0/sightline/HEAD/README.md
- [S6] AIR (Accenture) README, HERIDAL results + license: https://raw.githubusercontent.com/Accenture/AIR/master/README.md ; Zenodo HERIDAL VOC copy: https://zenodo.org/record/5662351
- [S8] Ultralytics VisDrone docs: https://docs.ultralytics.com/datasets/detect/visdrone ; Voxel51 card: https://docs.voxel51.com/dataset_zoo/datasets_hf/visdrone2019_det.html
- [S9] VisDrone official README: https://raw.githubusercontent.com/VisDrone/VisDrone-Dataset/master/README.md
- [S10] SARD: https://ieee-dataport.org/documents/search-and-rescue-image-dataset-person-detection-sard ; IEEE Access paper DOI 10.1109/ACCESS.2021.3063681 (https://doaj.org/article/d60a84a3ce864bf4a1d5a41efdbe6ca0) ; YOLOv8 on SARD: https://www.scitepress.org/Papers/2024/124116/124116.pdf
- [S11] TinyPerson: https://github.com/ucas-vg/TinyBenchmark ; https://raw.githubusercontent.com/ucas-vg/PointTinyBenchmark/TinyBenchmark/README.md ; https://huggingface.co/datasets/shijli/tinyperson ; https://arxiv.org/pdf/2009.07506
- [S12] WiSARD: https://sites.google.com/uw.edu/wisard/ ; https://arxiv.org/pdf/2309.04453
- [S13] SeaDronesSee: https://arxiv.org/pdf/2105.01922 ; https://paperswithcode.com/dataset/s-odv2
- [S14] Okutama-Action: https://github.com/miquelmarti/Okutama-Action ; https://arxiv.org/pdf/1706.03038
- [S15] AU-AIR: https://arxiv.org/pdf/2001.11737 ; https://www.v7labs.com/open-datasets/au-air-dataset
- [S16] NOMAD: https://arxiv.org/pdf/2309.09518 ; https://github.com/ArtRuss/NOMAD
- [S17] C2A: https://arxiv.org/pdf/2408.04922 ; https://github.com/Ragib-Amin-Nihal/C2A
- [S18] C2A-cluster (cvit): https://raw.githubusercontent.com/AntonioDantas/cvit/HEAD/README.md
- [S19] LaDD: https://github.com/lacmus-foundation/ladd-utils ; https://github.com/lacmus-foundation/lacmus ; https://datasetninja.com/lacmus-drone-dataset ; https://habr.com/ru/post/483616/
- [S20] Stanford Drone Dataset: https://cvgl.stanford.edu/projects/uav_data/
- [S21] xBD: https://forums.fast.ai/t/interesting-challenge-project-xview2/58725 ; https://hyper.ai/en/datasets/13272
- [S22] OpenAerialMap terms: https://openaerialmap.org/legal ; https://community-cdn.openstreetmap.org/t/orthophotos-licensed-under-cc-inoam-should-not-be-used-directly-in-osm/112492
- [S23] Ultralytics on AGPL and weights: https://github.com/ultralytics/ultralytics/issues/2129 ; LICENSE: https://raw.githubusercontent.com/ultralytics/ultralytics/main/LICENSE
- [S24] SAHI: https://arxiv.org/pdf/2202.06934 ; https://github.com/obss/sahi
- [S25] https://raw.githubusercontent.com/xuanandsix/VisDrone-yolov8/HEAD/README.md
- [S26] https://raw.githubusercontent.com/LSH9832/edgeyolo/HEAD/README.md
- [S27] VisDrone pedestrian per-class numbers (search result): https://www.joca.cn/EN/Y2025/V45/I12/4021 ; https://assets-eu.researchsquare.com/files/rs-10147699/v1/fdf66213fdafc6465c94aa58.pdf
- [S28] Ultralytics train docs (MPS): https://docs.ultralytics.com/modes/train/
- [S29] Roboflow, M4 Macs: https://blog.roboflow.com/putting-the-new-m4-macs-to-the-test/
- [S30] Ultralytics MPS issues: https://github.com/ultralytics/ultralytics/issues/2172 ; /22621 ; /24065 ; /9933 ; /7554
- Licenses checked via raw LICENSE files: obss/sahi (MIT), lyuwenyu/RT-DETR (Apache-2.0), open-mmlab/mmdetection (Apache-2.0), Megvii-BaseDetection/YOLOX (Apache-2.0), MultimediaTechLab/YOLO (MIT), pytorch/vision (BSD-3), ckyrkou/AIDER (GPL-3.0), LSH9832/edgeyolo (Apache-2.0), ucas-vg/PointTinyBenchmark (MIT).
