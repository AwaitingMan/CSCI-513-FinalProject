"""Render a simulator run directory into the demo MP4 (1920x1080, 30 fps, H.264, yuv420p) and still PNGs.

  .venv/bin/python -m swarm.demo.render runs/demo                      # -> runs/demo/demo.mp4 + runs/demo/stills/
  .venv/bin/python -m swarm.demo.render runs/demo --speed 4 --feed s1

Layout: left, the map (LINZ ground photo, coverage shading per scout, trails, coordinator and radio links, no-fly
zones, obstacles, true victims, fused tags by state, fault markers and banners, the area re-split after a failure);
right, one scout's camera feed with detector boxes from detections.jsonl (when the run has it), a drone status and
legend sidebar, a coverage-vs-time plot and the mission clock. Captions are drawn into the frames (no narration).
Every number on screen comes from the run's files. ffmpeg is only used to encode raw RGB frames.
"""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from swarm.demo.rundata import DRONES, SCOUTS, RunData, load_run

W, H = 1920, 1080
FFMPEG_CANDIDATES = ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "ffmpeg")

# Colours (RGB). Scouts: blue / orange / purple, coordinator white; faults red.
COL = {"s0": (41, 182, 246), "s1": (255, 152, 0), "s2": (224, 64, 251), "c": (255, 255, 255)}
RED = (255, 48, 48)
GREEN = (0, 230, 118)
YELLOW = (255, 235, 59)
GREY = (158, 158, 158)
BG = (18, 20, 26)
PANEL = (30, 33, 41)
TINT = 0.27                          # opacity of the per-scout coverage tint
TEXT = (235, 237, 242)
MUTED = (165, 170, 182)

# Layout boxes (x, y, w, h)
HEADER_H = 64
MAP_BOX = (20, 74, 640, 912)
FEED_BOX = (684, 108, 960, 720)
SIDE_BOX = (1664, 72, 236, 756)
PLOT_BOX = (684, 840, 1216, 146)
CAP_BOX = (20, 996, 1880, 72)


# ---------------------------------------------------------------- fonts
def _font_paths():
    import matplotlib
    d = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return d / "DejaVuSans.ttf", d / "DejaVuSans-Bold.ttf"


_FONTS: dict = {}


def font(size: int, bold: bool = False):
    key = (size, bold)
    if key not in _FONTS:
        reg, bld = _font_paths()
        p = bld if bold else reg
        try:
            _FONTS[key] = ImageFont.truetype(str(p), size)
        except OSError:
            _FONTS[key] = ImageFont.load_default(size=size)
    return _FONTS[key]


def text(draw: ImageDraw.ImageDraw, xy, s: str, size: int, fill=TEXT, bold=False, anchor="la", stroke=0):
    draw.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor,
              stroke_width=stroke, stroke_fill=(0, 0, 0) if stroke else None)


def text_w(s: str, size: int, bold=False) -> int:
    return int(font(size, bold).getlength(s))


def wrap(s: str, size: int, max_w: int, bold=False) -> list:
    words, lines, cur = s.split(), [], ""
    for w_ in words:
        cand = (cur + " " + w_).strip()
        if text_w(cand, size, bold) <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w_
    if cur:
        lines.append(cur)
    return lines


# ---------------------------------------------------------------- captions and timing
@dataclass
class Caption:
    t_sim: float
    text: str
    kind: str                        # info | good | fault | warn
    key: str
    v_start: float = 0.0             # video seconds (set by schedule)
    v_end: float = 0.0


def build_captions(R: RunData) -> list:
    caps = []
    ta = R.events_of("task_assigned")
    if ta:
        t0 = min(e["t"] for e in ta)
        n = len({e["details"].get("scout") for e in ta if abs(e["t"] - t0) < 1e-6})
        caps.append(Caption(t0, f"Takeoff: the coordinator splits the search area between {n} scouts", "info", "takeoff"))
    tc = R.events_of("tag_created")
    if tc:
        e = tc[0]
        caps.append(Caption(e["t"], f"First victim tag: scout {e['details'].get('scout', '?')} reports a possible person",
                            "good", "first_detection"))
    elif R.has_detections:
        first = None
        for (s, idx), d in R.detections.items():
            if d:
                rows = [r for r in R.frame_rows.get(s, []) if r["frame_idx"] == idx]
                if rows and (first is None or rows[0]["t"] < first[0]):
                    first = (rows[0]["t"], s)
        if first:
            caps.append(Caption(first[0], f"First detection: scout {first[1]}'s detector fires", "good", "first_detection"))
    tf = R.events_of("tag_confirmed")
    if tf:
        caps.append(Caption(tf[0]["t"], "First victim confirmed: second look raised the fused confidence", "good",
                            "first_confirmed"))
    hb = {e["details"].get("scout"): e for e in R.events_of("hb_timeout")}
    for e in R.events_of("scout_fail"):
        s = e["actor"]
        how = "keeps flying but stops talking" if e["details"].get("silent_drift") else "stops talking and lands"
        caps.append(Caption(e["t"], f"Injected fault: scout {s} {how}", "fault", f"fail_{s}"))
    for e in R.events_of("scout_declared_failed"):
        s = e["details"].get("scout", "?")
        silent = hb.get(s, {}).get("details", {}).get("silent_s")
        why = f" after {silent:.1f} s without a heartbeat" if silent is not None else ""
        caps.append(Caption(e["t"], f"Coordinator declares scout {s} failed{why}", "fault", f"declared_{s}"))
    for e in R.events_of("reassigned"):
        d = e["details"]
        if d.get("reason") == "failure":
            who = " and ".join(d.get("scouts", []))
            caps.append(Caption(e["t"], f"Uncovered area (white) is re-split between {who}", "warn", "reassigned"))
    for e in R.events_of("scout_rejoin"):
        caps.append(Caption(e["t"], f"Scout {e['details'].get('scout', '?')} rejoins", "info", "rejoin"))
    for e in R.events_of("blackout_start"):
        ln = e["details"].get("end", e["t"]) - e["t"]
        caps.append(Caption(e["t"], f"Coordinator radio blackout ({ln:.0f} s): scouts finish their task, then hold",
                            "warn", "blackout"))
    for e in R.events_of("blackout_end"):
        caps.append(Caption(e["t"], "Radio link restored", "info", "blackout_end"))
    for e in R.events_of("mission_complete"):
        cov = R.col("cov", e["t"])          # same source as the coverage plot (trace.csv)
        caps.append(Caption(e["t"], f"Mission complete: {cov * 100:.0f}% of the reachable area covered at "
                                    f"t = {e['t']:.0f} s", "good", "complete"))
    if ta:
        t_first_fault = min([e["t"] for e in R.events_of("scout_fail", "blackout_start")] or [R.t_end])
        t_x = min(25.0, 0.3 * t_first_fault)
        if t_x > min(e["t"] for e in ta) + 5:
            caps.append(Caption(t_x, "Each scout sweeps its region; the tint shows what its camera has seen", "info",
                                "explain"))
    caps.sort(key=lambda c: c.t_sim)
    return caps


def slow_windows(R: RunData, pre: float = 3.0, post: float = 8.0) -> list:
    """Sim-time windows played slower: from just before a scout fault until just after its reassignment."""
    wins = []
    for e in R.events_of("scout_fail"):
        s = e["actor"]
        t_end = e["t"] + 4.0
        for d in R.events_of("reassigned"):
            if d["t"] >= e["t"] and s in d["details"].get("failed", []):
                t_end = d["t"]
                break
        wins.append([max(e["t"] - pre, 0.0), t_end + post])
    wins.sort()
    merged = []
    for w_ in wins:
        if merged and w_[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], w_[1])
        else:
            merged.append(w_)
    return merged


def sim_times(t_end: float, fps: int, base: float, wins: list, slow: float) -> np.ndarray:
    ts, t = [], 0.0
    while t <= t_end + 1e-9:
        ts.append(t)
        sp = slow if any(a <= t < b for a, b in wins) else base
        t += sp / fps
    return np.asarray(ts)


def auto_speed(t_end: float, wins: list, slow: float, main_s: float) -> float:
    t_slow = sum(min(b, t_end) - max(a, 0.0) for a, b in wins if b > 0 and a < t_end)
    rest = main_s - t_slow / slow
    if rest <= 1.0:
        return max(t_end / max(main_s, 1.0), 1.0)
    return max((t_end - t_slow) / rest, 1.0)


def schedule_captions(caps: list, times: np.ndarray, fps: int, offset_s: float, dur: float = 4.5, min_dur: float = 3.0):
    """Place captions in video time: each starts at its event (or when the previous one has had min_dur)."""
    prev = None
    for c in caps:
        k = int(np.searchsorted(times, c.t_sim - 1e-6))
        c.v_start = offset_s + k / fps
        if prev is not None and c.v_start < prev.v_start + min_dur:
            c.v_start = prev.v_start + min_dur
        c.v_end = c.v_start + dur
        if prev is not None:
            prev.v_end = min(prev.v_end, c.v_start)
        prev = c


# ---------------------------------------------------------------- the renderer
class Renderer:
    def __init__(self, R: RunData, feed: str = "auto", gt_boxes: bool = False):
        self.R = R
        self.gt_boxes = gt_boxes
        self.t_cut = None
        self.feed = self._pick_feed(feed)
        mx, my, mw, mh = MAP_BOX
        s = min(mw / R.width_m, mh / R.height_m)
        self.pw, self.ph = int(round(R.width_m * s)), int(round(R.height_m * s))
        self.mx0 = mx + (mw - self.pw) // 2
        self.my0 = my + (mh - self.ph) // 2
        self.ppm = s                                          # panel pixels per metre
        self.fail = {e["actor"]: e["t"] for e in R.events_of("scout_fail")}
        self.declared = {e["details"].get("scout"): e["t"] for e in R.events_of("scout_declared_failed")}
        self.reassign = [e for e in R.events_of("reassigned") if e["details"].get("reason") == "failure"]
        self.reassign_cells = {}
        for e in self.reassign:
            m = R.reachable & (R.cover_t > e["t"] + 1e-6)
            self.reassign_cells[e["t"]] = np.argwhere(m)
        self.tags = self._tag_history()
        self._build_map_base()
        self._build_static()
        self.cov_drawn = np.zeros(R.grid_shape, bool)
        self.map_cov = self.map_base.copy()
        self.trail_rgb = np.zeros_like(self.map_base)
        self.trail_a = np.zeros(self.map_base.shape[:2], np.uint8)
        self.trail_row = 0
        self._feed_cache = (None, None)
        self.blackouts = []
        for e in R.events_of("blackout_start"):
            self.blackouts.append((e["t"], e["details"].get("end", e["t"])))

    # ---------------------------------------------------------------- setup
    def _pick_feed(self, feed: str) -> str:
        R = self.R
        if feed != "auto":
            return feed
        killed = {e["actor"] for e in R.events_of("scout_fail")}
        cands = [s for s in SCOUTS if s not in killed and R.frame_times.get(s)] or \
                [s for s in SCOUTS if R.frame_times.get(s)] or list(SCOUTS)
        if R.has_detections:
            n = {s: sum(len(d) for (sc, _), d in R.detections.items() if sc == s) for s in cands}
            if max(n.values(), default=0) > 0:
                return max(cands, key=lambda s: (n[s], -SCOUTS.index(s)))
        return max(cands, key=lambda s: (len(R.frame_times.get(s, [])), -SCOUTS.index(s)))

    def w2p(self, x, y):
        """World metres -> panel pixel (float), panel-local."""
        return x * self.ppm, (self.R.height_m - y) * self.ppm

    def _tag_history(self) -> list:
        """[(track_id, x, y, t_created, [(t, state), ...])] from tag_created + track_state events."""
        tracks = {}
        for e in self.R.events:
            d = e.get("details", {})
            if e["type"] == "tag_created":
                xy = d.get("xy") or [None, None]
                tracks[d["track_id"]] = [d["track_id"], xy[0], xy[1], e["t"], [(e["t"], "TENTATIVE")]]
            elif e["type"] == "track_state" and d.get("track_id") in tracks:
                tracks[d["track_id"]][4].append((e["t"], d.get("new", "TENTATIVE")))
        return [v for v in tracks.values() if v[1] is not None]

    def _load_photo(self):
        R = self.R
        img = R.meta.get("imagery", {})
        size = R.meta.get("config", {}).get("map_size", "small")
        tiles = [t for t in img.get("tiles", []) if Path(t).exists()]
        try:
            from swarm.sim.imagery import load_ground
            if not tiles:
                raise FileNotFoundError("no LINZ tile from meta.json on disk")
            g = load_ground(size, tiles)
            bgr = cv2.resize(g.bgr, (self.pw, self.ph), interpolation=cv2.INTER_AREA)
            self.photo_ok = True
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception as ex:                                   # placeholder background, flagged on screen
            print(f"demo: ground photo not loaded ({ex}); using a plain background", file=sys.stderr)
            self.photo_ok = False
            return np.full((self.ph, self.pw, 3), (70, 74, 64), np.uint8)

    def _build_map_base(self):
        R = self.R
        base = (self._load_photo().astype(np.float32) * 0.82).astype(np.uint8)
        # obstacles: dark blocks
        for x0, y0, x1, y1, *_ in R.obstacles:
            p0, p1 = self.w2p(x0, y1), self.w2p(x1, y0)
            a = (int(round(p0[0])), int(round(p0[1])))
            b = (int(round(p1[0])) - 1, int(round(p1[1])) - 1)
            ov = base.copy()
            cv2.rectangle(ov, a, b, (40, 40, 46), -1)
            base = cv2.addWeighted(ov, 0.75, base, 0.25, 0)
            cv2.rectangle(base, a, b, (10, 10, 12), 2)
        # no-fly zones: translucent red with hatching and outline
        for poly in R.nfz:
            pts = np.array([self.w2p(x, y) for x, y in poly], np.float32)
            ipts = np.round(pts).astype(np.int32)
            ov = base.copy()
            cv2.fillPoly(ov, [ipts], (200, 30, 30))
            base = cv2.addWeighted(ov, 0.38, base, 0.62, 0)
            mask = np.zeros(base.shape[:2], np.uint8)
            cv2.fillPoly(mask, [ipts], 255)
            hatch = np.zeros_like(mask)
            for k in range(-self.ph, self.pw + self.ph, 12):
                cv2.line(hatch, (k, 0), (k + self.ph, self.ph), 255, 2)
            base[(mask > 0) & (hatch > 0)] = (235, 70, 70)
            cv2.polylines(base, [ipts], True, RED, 3, cv2.LINE_AA)
        self.map_base = base
        # cell rectangles in panel pixels
        ny, nx = R.grid_shape
        self.cell_rect = {}
        for r in range(ny):
            for c in range(nx):
                p0 = self.w2p(c * R.cell_m, (r + 1) * R.cell_m)
                p1 = self.w2p((c + 1) * R.cell_m, r * R.cell_m)
                self.cell_rect[(r, c)] = (int(round(p0[0])), int(round(p0[1])), int(round(p1[0])), int(round(p1[1])))

    def _build_static(self):
        """Background with fixed labels, panel frames, legend and plot axes."""
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W, HEADER_H], fill=PANEL)
        text(d, (24, HEADER_H // 2), "UAV swarm search and rescue", 34, bold=True, anchor="lm")
        sub = f"simulation, {self.R.width_m:.0f} x {self.R.height_m:.0f} m map"
        sx0 = 24 + text_w("UAV swarm search and rescue", 34, True) + 18
        text(d, (sx0, HEADER_H // 2 + 3), sub, 26, fill=MUTED, anchor="lm")
        self.banner_span = (sx0 + text_w(sub, 26) + 24, 1560)       # free header space for fault banners
        # feed title
        fx, fy, fw, fh = FEED_BOX
        text(d, (fx, fy - 8), f"Live camera: scout {self.feed}", 26, bold=True, fill=COL.get(self.feed, TEXT),
             anchor="ld")
        text(d, (fx + fw, fy - 8), "simulated render", 22, fill=MUTED, anchor="rd")
        # sidebar
        sx, sy, sw, sh = SIDE_BOX
        d.rounded_rectangle([sx, sy, sx + sw, sy + sh], 10, fill=PANEL)
        text(d, (sx + 14, sy + 12), "Drones", 26, bold=True)
        attrib = "Photo: LINZ, CC BY 4.0" if self.photo_ok else "no ground photo"
        text(d, (sx + 14, sy + sh - 14), attrib, 18, fill=MUTED, anchor="ld")
        ly = sy + 300
        text(d, (sx + 14, ly), "Map key", 26, bold=True)
        self.legend_y = ly + 44
        # plot frame
        px, py, pw, ph = PLOT_BOX
        d.rounded_rectangle([px, py, px + pw, py + ph], 10, fill=PANEL)
        text(d, (px + 18, py + 18), "Area covered", 24, bold=True)
        self.plot_area = (px + 300, py + 16, pw - 300 - 48, ph - 16 - 34)   # x, y, w, h of the axes
        ax, ay, aw, ah = self.plot_area
        d.line([ax, ay, ax, ay + ah, ax + aw, ay + ah], fill=MUTED, width=2)
        for v in (0, 50, 100):
            yy = ay + ah - ah * v / 100
            text(d, (ax - 10, yy), f"{v}%", 20, fill=MUTED, anchor="rm")
            if v:
                d.line([ax, yy, ax + aw, yy], fill=(60, 64, 74), width=1)
        T = self.R.t_end
        step = next(st for st in (10, 30, 60, 120, 180, 300, 600, 1200, 1800) if T / st <= 7)
        for tv in np.arange(0, T + 1e-6, step):
            xx = ax + aw * tv / T
            text(d, (xx, ay + ah + 6), f"{int(tv)} s", 20, fill=MUTED, anchor="ma")
        # caption strip
        cx, cy, cw, ch = CAP_BOX
        d.rounded_rectangle([cx, cy, cx + cw, cy + ch], 12, fill=PANEL)
        # map frame + attribution
        mx, my, mw, mh = MAP_BOX
        d.rectangle([self.mx0 - 2, self.my0 - 2, self.mx0 + self.pw + 1, self.my0 + self.ph + 1], outline=(70, 74, 84),
                    width=2)
        self.static = np.asarray(im).copy()
        self._legend_items()

    def _legend_items(self):
        sx, sy, sw, sh = SIDE_BOX
        im = Image.fromarray(self.static)
        d = ImageDraw.Draw(im)
        y = self.legend_y
        x0 = sx + 18
        tx = sx + 56
        fs = 22

        def row(label, draw_icon):
            nonlocal y
            draw_icon(d, x0, y + 13)
            text(d, (tx, y + 13), label, fs, anchor="lm")
            y += 38

        def scout_icon(dd, x, yy):
            for i, s in enumerate(SCOUTS):
                dd.ellipse([x - 2 + i * 11, yy - 5, x + 8 + i * 11, yy + 5], fill=COL[s], outline=(0, 0, 0))
        row("Scout + trail", scout_icon)
        row("Coordinator", lambda dd, x, yy: dd.polygon([(x + 12, yy - 10), (x + 22, yy), (x + 12, yy + 10), (x + 2, yy)],
                                                         fill=COL["c"], outline=(0, 0, 0)))
        row("Covered (tint)", lambda dd, x, yy: [dd.rectangle([x + i * 11, yy - 9, x + 9 + i * 11, yy + 9],
                                                             fill=tuple(int(TINT * c + (1 - TINT) * 110) for c in COL[s]))
                                                for i, s in enumerate(SCOUTS)])
        row("True victim", lambda dd, x, yy: dd.ellipse([x + 4, yy - 9, x + 22, yy + 9], outline=(255, 255, 255), width=3))
        row("Tag: tentative", lambda dd, x, yy: dd.rectangle([x + 5, yy - 8, x + 21, yy + 8], outline=YELLOW, width=3))
        row("Tag: confirmed", lambda dd, x, yy: dd.rectangle([x + 5, yy - 8, x + 21, yy + 8], fill=GREEN,
                                                              outline=(0, 0, 0)))
        row("Tag: rejected", lambda dd, x, yy: [dd.line([x + 6, yy - 7, x + 20, yy + 7], fill=GREY, width=3),
                                                dd.line([x + 6, yy + 7, x + 20, yy - 7], fill=GREY, width=3)])
        row("No-fly zone", lambda dd, x, yy: dd.rectangle([x + 2, yy - 9, x + 24, yy + 9], fill=(150, 50, 50),
                                                           outline=RED, width=2))
        row("Obstacle", lambda dd, x, yy: dd.rectangle([x + 2, yy - 9, x + 24, yy + 9], fill=(40, 40, 46),
                                                        outline=(0, 0, 0), width=2))
        row("Failed scout", lambda dd, x, yy: [dd.line([x + 4, yy - 9, x + 22, yy + 9], fill=RED, width=4),
                                               dd.line([x + 4, yy + 9, x + 22, yy - 9], fill=RED, width=4)])
        self.static = np.asarray(im).copy()

    # ---------------------------------------------------------------- dynamic map
    def _update_coverage(self, t: float):
        R = self.R
        new = (R.cover_t <= t + 1e-6) & ~self.cov_drawn & R.reachable
        if not new.any():
            return
        for r, c in np.argwhere(new):
            x0, y0, x1, y1 = self.cell_rect[(r, c)]
            s = SCOUTS[R.cover_by[r, c]] if R.cover_by[r, c] >= 0 else "c"
            col = np.array(COL[s], np.float32)
            blk = self.map_cov[y0:y1, x0:x1].astype(np.float32)
            self.map_cov[y0:y1, x0:x1] = ((1 - TINT) * blk + TINT * col).astype(np.uint8)
        self.cov_drawn |= new

    def _pos(self, d: str, row: int):
        c = self.R.cols
        return c[f"x_{d}"][row], c[f"y_{d}"][row], c[f"z_{d}"][row]

    def _update_trails(self, t: float):
        R = self.R
        row = R.row_at(t)
        for k in range(max(self.trail_row, 1), row + 1):
            for s in SCOUTS:
                x0, y0, z0 = self._pos(s, k - 1)
                x1, y1, z1 = self._pos(s, k)
                if z1 < 1.0:
                    continue
                a = tuple(int(round(v * 4)) for v in self.w2p(x0, y0))
                b = tuple(int(round(v * 4)) for v in self.w2p(x1, y1))
                cv2.line(self.trail_rgb, a, b, COL[s], 2, cv2.LINE_AA, shift=2)
                cv2.line(self.trail_a, a, b, 255, 2, cv2.LINE_AA, shift=2)
        self.trail_row = max(self.trail_row, row + 1)

    def render_map(self, t: float, v_now: float, caps) -> tuple:
        """Returns (panel RGB, list of text draw ops in panel coordinates)."""
        R = self.R
        self._update_coverage(t)
        self._update_trails(t)
        a = (self.trail_a.astype(np.float32) * (0.75 / 255.0))[..., None]
        m = (self.map_cov.astype(np.float32) * (1 - a) + self.trail_rgb.astype(np.float32) * a).astype(np.uint8)
        ops = []
        row = R.row_at(t)
        S = 4                                                       # subpixel shift for anti-aliased drawing

        def ip(x, y):
            px, py = self.w2p(x, y)
            return int(round(px * S)), int(round(py * S))

        # area re-split after a failure: uncovered cells, white
        for e in self.reassign:
            if t >= e["t"]:
                mask = np.zeros(m.shape[:2], np.uint8)
                for r, c in self.reassign_cells[e["t"]]:
                    if R.cover_t[r, c] > t + 1e-6:
                        x0, y0, x1, y1 = self.cell_rect[(r, c)]
                        mask[y0:y1, x0:x1] = 255
                if mask.any():
                    ov = m.copy()
                    ov[mask > 0] = (255, 255, 255)
                    m = cv2.addWeighted(ov, 0.45, m, 0.55, 0)
                    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(m, cnts, -1, (0, 0, 0), 4)
                    cv2.drawContours(m, cnts, -1, (255, 255, 255), 2)
        # true victims (simulation truth)
        for vx, vy in R.victims:
            p = ip(vx, vy)
            cv2.circle(m, p, 8 * S, (0, 0, 0), 4, cv2.LINE_AA, shift=2)
            cv2.circle(m, p, 8 * S, (255, 255, 255), 2, cv2.LINE_AA, shift=2)
        # tags by current state
        for tid, x, y, tc, hist in self.tags:
            if t < tc:
                continue
            st = [s_ for tt, s_ in hist if tt <= t + 1e-6][-1]
            px, py = (int(round(v)) for v in self.w2p(x, y))
            if st == "CONFIRMED":
                cv2.rectangle(m, (px - 10, py - 10), (px + 10, py + 10), GREEN, -1)
                cv2.rectangle(m, (px - 10, py - 10), (px + 10, py + 10), (0, 0, 0), 2)
            elif st == "REJECTED":
                for col_, th in (((0, 0, 0), 4), (GREY, 2)):          # small: rejected tags are secondary
                    cv2.line(m, (px - 5, py - 5), (px + 5, py + 5), col_, th, cv2.LINE_AA)
                    cv2.line(m, (px - 5, py + 5), (px + 5, py - 5), col_, th, cv2.LINE_AA)
            else:
                cv2.rectangle(m, (px - 11, py - 11), (px + 11, py + 11), (0, 0, 0), 6)
                cv2.rectangle(m, (px - 10, py - 10), (px + 10, py + 10), YELLOW, 3)
        # camera footprint of the feed scout
        fr = R.latest_frame(self.feed, t)
        rate = float(R.camera.get("rate_hz", 1.0) or 1.0)
        if fr is not None and t - fr["t"] <= 1.5 / rate + 0.05 and R.camera:
            from swarm.demo.rundata import _cam_footprint
            fp = _cam_footprint(fr["true_pose"], R.camera)
            if len(fp):
                pts = np.array([ip(x, y) for x, y in fp], np.int32)
                cv2.polylines(m, [pts], True, (0, 0, 0), 4, cv2.LINE_AA, shift=2)
                cv2.polylines(m, [pts], True, (255, 255, 255), 2, cv2.LINE_AA, shift=2)
        # radio links coordinator -> live scouts
        cxw, cyw, czw = self._pos("c", row)
        blackout = R.cols.get("blackout") is not None and R.cols["blackout"][row] > 0.5
        if not blackout:
            ov = m.copy()
            for s in SCOUTS:
                if R.cols[f"alive_{s}"][row] > 0.5 and R.cols[f"truly_failed_{s}"][row] < 0.5:
                    x, y, z = self._pos(s, row)
                    if z > 1.0:
                        cv2.line(ov, ip(cxw, cyw), ip(x, y), (255, 255, 255), 2, cv2.LINE_AA, shift=2)
            m = cv2.addWeighted(ov, 0.45, m, 0.55, 0)
        # recent tails (last 15 s), thicker
        r0 = max(R.row_at(t - 15.0), 0)
        for d in DRONES:
            xs, ys, zs = (R.cols[f"{k}_{d}"][r0:row + 1] for k in "xyz")
            ok = zs > 1.0
            if ok.sum() >= 2:
                pts = np.array([ip(x, y) for x, y in zip(xs[ok], ys[ok])], np.int32)
                cv2.polylines(m, [pts], False, (0, 0, 0), 6, cv2.LINE_AA, shift=2)
                cv2.polylines(m, [pts], False, COL[d], 3, cv2.LINE_AA, shift=2)
        # drones
        for d in DRONES:
            x, y, z = self._pos(d, row)
            p = ip(x, y)
            px, py = p[0] / S, p[1] / S
            failed = d in self.fail and t >= self.fail[d]
            if d == "c":
                r_ = 12 * S
                poly = np.array([(p[0], p[1] - r_), (p[0] + r_, p[1]), (p[0], p[1] + r_), (p[0] - r_, p[1])], np.int32)
                cv2.fillPoly(m, [poly], COL["c"], cv2.LINE_AA, shift=2)
                cv2.polylines(m, [poly], True, (0, 0, 0), 2, cv2.LINE_AA, shift=2)
                crowd = any(np.hypot(*(np.subtract(self.w2p(*self._pos(s_, row)[:2]), (px, py)))) < 60
                            for s_ in SCOUTS)
                if not crowd:
                    ops.append((px + 16, py, "coordinator", 20, TEXT, "lm"))
                if blackout:
                    ops.append((px, py + 18, "LINK DOWN", 22, RED, "ma"))
                continue
            if failed:
                k = 13
                cv2.circle(m, p, 17 * S, RED, 3, cv2.LINE_AA, shift=2)
                cv2.line(m, (p[0] - k * S, p[1] - k * S), (p[0] + k * S, p[1] + k * S), RED, 5, cv2.LINE_AA, shift=2)
                cv2.line(m, (p[0] - k * S, p[1] + k * S), (p[0] + k * S, p[1] - k * S), RED, 5, cv2.LINE_AA, shift=2)
                lab = f"{d} FAILED" if d in self.declared and t >= self.declared[d] else f"{d} LOST"
                ops.append((px + 20, py, lab, 22, RED, "lm"))
                # pulse for 4 video seconds after the fault
                ages = [v_now - c.v_start for c in caps if c.key == f"fail_{d}"]
                if ages and 0 <= ages[0] < 4.0:
                    rr = int((20 + 30 * ((ages[0] * 1.2) % 1.0)) * S)
                    cv2.circle(m, p, rr, RED, 3, cv2.LINE_AA, shift=2)
            else:
                cv2.circle(m, p, 10 * S, (0, 0, 0), -1, cv2.LINE_AA, shift=2)
                cv2.circle(m, p, 8 * S, COL[d], -1, cv2.LINE_AA, shift=2)
                dx, anc = {"s0": (-12, "rb"), "s1": (0, "mb"), "s2": (12, "lb")}.get(d, (12, "lb"))
                ops.append((px + dx, py - 12, d, 22, COL[d], anc))
        # banners on the map for faults
        for s, tf in self.fail.items():
            td = self.declared.get(s)
            if tf <= t and (td is None or t < td):
                ops.append(("banner", f"SCOUT {s} LOST", RED))
            elif td is not None and td <= t:
                age = [v_now - c.v_start for c in caps if c.key == f"declared_{s}"]
                if age and age[0] < 8.0:
                    ops.append(("banner", f"SCOUT {s} DECLARED FAILED", RED))
        return m, ops

    # ---------------------------------------------------------------- feed
    def render_feed(self, t: float):
        R = self.R
        fw, fh = FEED_BOX[2], FEED_BOX[3]
        fr = R.latest_frame(self.feed, t)
        ops = []
        dead = self.feed in self.fail and t >= self.fail[self.feed]
        if fr is None:
            img = np.zeros((fh, fw, 3), np.uint8)
            ops.append((fw / 2, fh / 2, "waiting for takeoff", 34, MUTED, "mm"))
            return img, ops
        key = (fr["scout_id"], fr["frame_idx"])
        if self._feed_cache[0] != key:
            p = R.frame_path(*key)
            im = cv2.imread(str(p)) if p.exists() else None
            if im is None:
                img = np.zeros((fh, fw, 3), np.uint8)
                self._feed_cache = (key, (img, False))
            else:
                sx = fw / im.shape[1]
                sy = fh / im.shape[0]
                img = cv2.cvtColor(cv2.resize(im, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                if self.gt_boxes:
                    for o in fr.get("objects", []):
                        if o.get("kind") == "victim":
                            x1, y1, x2, y2 = o["bbox"]
                            cv2.rectangle(img, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)),
                                          (255, 255, 255), 1)
                for x1, y1, x2, y2, sc in R.detections.get(key, []):
                    a, b = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
                    cv2.rectangle(img, (a[0] - 2, a[1] - 2), (b[0] + 2, b[1] + 2), (0, 0, 0), 6)
                    cv2.rectangle(img, a, b, GREEN, 3)
                self._feed_cache = (key, (img, True))
        img, ok = self._feed_cache[1]
        img = img.copy()
        if ok:
            fx_s = fw / float(R.camera.get("width_px", 1280) or 1280)
            fy_s = fh / float(R.camera.get("height_px", 960) or 960)
            for x1, y1, x2, y2, sc in R.detections.get(key, []):
                lab = f"det {sc:.2f}"
                lx = min(max(x1 * fx_s, 4), fw - text_w(lab, 22, True) - 6)
                ly = y1 * fy_s - 6 if y1 * fy_s > 70 else y2 * fy_s + 28      # below the box near the top strip
                ops.append((lx, ly, lab, 22, GREEN, "lb"))
        if dead:
            img = (img * 0.35).astype(np.uint8)
            ops.append((fw / 2, fh / 2, "SIGNAL LOST", 56, RED, "mm"))
        # top-left info strip
        alt = fr["true_pose"][2]
        ops.append(("strip", f"frame {fr['frame_idx']}   t = {fr['t']:.0f} s   altitude {alt:.0f} m"))
        if not R.has_detections:
            ops.append(("note", "detector output not in this run"))
        else:
            nd = len(R.detections.get(key, []))
            ops.append(("note", f"detections in frame: {nd}"))
        return img, ops

    # ---------------------------------------------------------------- one frame
    def status_of(self, d: str, t: float) -> tuple:
        R = self.R
        row = R.row_at(t)
        if d in self.declared and t >= self.declared[d]:
            return "FAILED", RED
        if d in self.fail and t >= self.fail[d]:
            return "LOST", RED
        z = R.cols[f"z_{d}"][row]
        if z < 0.5:
            done = any(e["t"] <= t for e in R.events_of("mission_complete"))
            return ("landed" if done or t > 5 else "on pad"), MUTED
        bo = R.cols.get("blackout") is not None and R.cols["blackout"][row] > 0.5
        if d != "c" and bo:
            return "no link", YELLOW
        return "flying", GREEN

    def frame(self, t: float, v_now: float, speed: float, caps: list) -> np.ndarray:
        R = self.R
        out = self.static.copy()
        m, map_ops = self.render_map(t, v_now, caps)
        out[self.my0:self.my0 + self.ph, self.mx0:self.mx0 + self.pw] = m
        fx, fy, fw, fh = FEED_BOX
        feed, feed_ops = self.render_feed(t)
        out[fy:fy + fh, fx:fx + fw] = feed
        # coverage curve
        ax, ay, aw, ah = self.plot_area
        row = R.row_at(t)
        T = R.t_end
        for a_, b_ in self.blackouts:
            if t >= a_:
                xa = int(ax + aw * a_ / T)
                xb = int(ax + aw * min(b_, t) / T)
                ov = out[ay:ay + ah, xa:max(xb, xa + 1)].astype(np.float32)
                out[ay:ay + ah, xa:max(xb, xa + 1)] = (0.6 * ov + 0.4 * np.array((120, 90, 20))).astype(np.uint8)
        for s, tf in self.fail.items():
            if t >= tf:
                xx = int(ax + aw * tf / T)
                cv2.line(out, (xx, ay), (xx, ay + ah), RED, 2)
        tt = R.t[:row + 1]
        cv_ = R.cols["cov"][:row + 1]
        step = max(1, len(tt) // 600)
        pts = np.c_[ax + aw * tt[::step] / T, ay + ah - ah * cv_[::step]]
        pts = np.vstack([pts, [ax + aw * tt[-1] / T, ay + ah - ah * cv_[-1]]])
        cv2.polylines(out, [np.round(pts * 4).astype(np.int32)], False, (255, 255, 255), 3, cv2.LINE_AA, shift=2)
        cv2.circle(out, (int(pts[-1, 0]), int(pts[-1, 1])), 6, (255, 255, 255), -1, cv2.LINE_AA)

        im = Image.fromarray(out)
        d = ImageDraw.Draw(im)
        # map texts
        for op in map_ops:
            if op[0] == "banner":
                _, s, col = op
                a0, a1 = self.banner_span
                sz = 28
                while text_w(s, sz, True) + 40 > a1 - a0 and sz > 20:
                    sz -= 2
                bw = text_w(s, sz, True) + 40
                bx = (a0 + a1 - bw) // 2
                by = 8
                d.rounded_rectangle([bx, by, bx + bw, by + HEADER_H - 16], 8, fill=col)
                text(d, (bx + bw // 2, HEADER_H // 2), s, sz, fill=(255, 255, 255), bold=True, anchor="mm")
                continue
            x, y, s, sz, col, anc = op
            x = min(max(x, 4), self.pw - text_w(s, sz, True) - 4) if anc.startswith("l") else x
            text(d, (self.mx0 + x, self.my0 + y), s, sz, fill=col, bold=True, anchor=anc, stroke=3)
        # feed texts
        for op in feed_ops:
            if op[0] == "strip":
                d.rectangle([fx, fy, fx + fw, fy + 38], fill=(0, 0, 0))
                text(d, (fx + 12, fy + 19), op[1], 22, fill=TEXT, anchor="lm")
                continue
            if op[0] == "note":
                text(d, (fx + fw - 12, fy + 19), op[1], 22, fill=MUTED, anchor="rm")
                continue
            x, y, s, sz, col, anc = op
            text(d, (fx + x, fy + y), s, sz, fill=col, bold=True, anchor=anc, stroke=3)
        # header clock
        mm, ss = divmod(int(t), 60)
        clock = f"t = {mm}:{ss:02d}"
        text(d, (W - 24, HEADER_H // 2), clock, 36, bold=True, anchor="rm")
        sp = f"{speed:.0f}x speed" if speed >= 1.5 else ("real time" if abs(speed - 1) < 0.05 else f"{speed:.1f}x speed")
        text(d, (W - 24 - text_w(clock, 36, True) - 24, HEADER_H // 2 + 2), sp, 26, fill=MUTED, anchor="rm")
        # sidebar status
        sx, sy, sw, sh = SIDE_BOX
        y = sy + 58
        for dr in DRONES:
            st, col = self.status_of(dr, t)
            lab = "coord" if dr == "c" else dr
            d.ellipse([sx + 16, y + 4, sx + 34, y + 22], fill=COL[dr], outline=(0, 0, 0))
            text(d, (sx + 44, y + 13), lab, 24, bold=True, anchor="lm")
            text(d, (sx + sw - 14, y + 13), st, 24, fill=col, bold=True, anchor="rm")
            y += 36
        n_t = {"TENTATIVE": 0, "CONFIRMED": 0, "REJECTED": 0}
        for tid, x, yv, tc, hist in self.tags:
            if t >= tc:
                n_t[[s_ for tt_, s_ in hist if tt_ <= t + 1e-6][-1]] += 1
        y += 6
        text(d, (sx + 16, y + 13), f"Tags: {sum(n_t.values())}", 24, bold=True, anchor="lm")
        y += 30
        text(d, (sx + 16, y + 13), f"confirmed {n_t['CONFIRMED']}", 22, fill=GREEN, anchor="lm")
        y += 28
        text(d, (sx + 16, y + 13), f"rejected {n_t['REJECTED']}", 22, fill=GREY, anchor="lm")
        # plot value
        text(d, (PLOT_BOX[0] + 18, PLOT_BOX[1] + 56), f"{R.cols['cov'][row] * 100:.0f}%", 52,
             bold=True, anchor="la")
        # caption
        cur = [c for c in caps if c.v_start <= v_now < c.v_end]
        if cur:
            c = cur[-1]
            col = {"fault": RED, "warn": (255, 171, 64), "good": GREEN}.get(c.kind, (100, 181, 246))
            cx, cy, cw, ch = CAP_BOX
            d.rounded_rectangle([cx, cy, cx + 14, cy + ch], 6, fill=col)
            size = 38
            while text_w(c.text, size, True) > cw - 60 and size > 26:
                size -= 2
            text(d, (cx + 36, cy + ch // 2), c.text, size, bold=True, anchor="lm")
        return np.asarray(im)

    # ---------------------------------------------------------------- title and end cards
    def card(self, kind: str) -> np.ndarray:
        R = self.R
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        cfg = R.meta.get("config", {})
        fs = R.meta.get("fault_schedule", {})
        seed = R.meta.get("seed", cfg.get("seed"))
        size = cfg.get("map_size", "?")
        if kind == "title":
            text(d, (W // 2, 330), "Heterogeneous UAV swarm for search and rescue", 60, bold=True, anchor="mm")
            text(d, (W // 2, 420), "Simulated mission: 3 scouts + 1 coordinator", 40, fill=MUTED, anchor="mm")
            lines = [f"{size} map, {R.width_m:.0f} x {R.height_m:.0f} m, seed {seed}, fault level {fs.get('level', '?')}"]
            if fs.get("kill_scout"):
                lines.append(f"Injected faults: scout {fs['kill_scout']} lost at t = {fs.get('kill_time_s', 0):.0f} s, "
                             f"{fs.get('blackout_len_s', 0):.0f} s radio blackout, {fs.get('loss', 0) * 100:.0f}% packet loss")
            img = R.meta.get("imagery", {})
            if img.get("attribution"):
                lines.append("Ground photo: LINZ Hawke's Bay 2023 aerial imagery (CC BY 4.0)")
            crops = R.meta.get("crops", {}).get("person", {})
            if crops and not crops.get("placeholder", True):
                lines.append("Victims: real person crops pasted into the photo")
            elif crops:
                lines.append("Victims: PLACEHOLDER cartoon crops")
            for i, s in enumerate(lines):
                text(d, (W // 2, 540 + i * 56), s, 32, anchor="mm")
            return np.asarray(im)
        # end card
        summ = R.meta.get("summary", {})
        text(d, (W // 2, 200), "Mission summary (simulation)", 58, bold=True, anchor="mm")
        mc = R.events_of("mission_complete")
        rows = []
        if mc:
            rows.append(("Mission complete at", f"{mc[0]['t']:.0f} s"))
        elif "sim_seconds" in summ:
            why = " (time cap)" if summ.get("stop_reason") == "t_cap" else ""
            rows.append(("Not complete; run stopped at", f"{summ['sim_seconds']:.0f} s{why}"))
        if self.t_cut is not None and self.t_cut < R.t_end:
            rows.append(("Clip ends at", f"{self.t_cut:.0f} s of the run"))
        if "final_cov" in summ:
            rows.append(("Reachable area covered", f"{summ['final_cov'] * 100:.1f}%"))
        if "min_sep_m" in summ:
            rows.append(("Closest approach between drones", f"{summ['min_sep_m']:.1f} m"))
        if "min_nfz_sd_m" in summ:
            rows.append(("Closest distance to a no-fly zone", f"{summ['min_nfz_sd_m']:.1f} m"))
        for s, tf in self.fail.items():
            if s in self.declared:
                rows.append((f"Scout {s} declared failed after", f"{self.declared[s] - tf:.1f} s"))
        if self.tags:
            n_c = sum(1 for tr in self.tags if tr[4][-1][1] == "CONFIRMED")
            rows.append(("Fused tags / confirmed", f"{len(self.tags)} / {n_c}"))
        sc = R.score or {}                                   # score.json (swarm.experiments.score), when present
        num = lambda k: isinstance(sc.get(k), (int, float)) and not isinstance(sc.get(k), bool)
        if num("matched") and num("n_true"):
            rows.append(("Victims found (within 5 m)", f"{sc['matched']} of {sc['n_true']}"))
        keys = [("duplicates", "Duplicate reports", "{}")]
        if not (num("matched") and num("n_true")):
            keys.insert(0, ("recall", "Victim recall", "{:.2f}"))
        if num("n_reported") and sc["n_reported"] > 0:            # precision is undefined with no reports
            keys.insert(1, ("precision", "Victim precision", "{:.2f}"))
            rows.append(("Victims reported", f"{sc['n_reported']}"))
        for k, lab, fmt in keys + [
                            ("geotag_err_median_m", "Median geotag error (victim tags)", "{:.1f} m")]:
            if num(k):
                rows.append((lab, fmt.format(sc[k])))
        gap = min(66, (H - 190 - 300) // max(len(rows), 1))
        fs = 38 if gap >= 56 else 32
        y = 300 + gap // 2
        for lab, val in rows:
            text(d, (W // 2 - 30, y), lab, fs, fill=MUTED, anchor="rm")
            text(d, (W // 2 + 30, y), val, fs, bold=True, anchor="lm")
            y += gap
        split = ""
        try:
            from swarm.experiments.config import load as load_cfg
            c = load_cfg()
            tun = getattr(c, "tuning_seeds", None) or (c.get("seeds", {}).get("tuning") if isinstance(c, dict) else None)
            if tun is not None and seed in tun:
                split = " (tuning seed: demo only, not a reported result)"
        except Exception:
            pass
        text(d, (W // 2, H - 110), f"One run, seed {seed}{split}", 30, fill=MUTED, anchor="mm")
        return np.asarray(im)


# ---------------------------------------------------------------- encoding
def _ffmpeg() -> str:
    for c in FFMPEG_CANDIDATES:
        p = shutil.which(c) if not c.startswith("/") else (c if Path(c).exists() else None)
        if p:
            return p
    raise FileNotFoundError("ffmpeg not found")


class Encoder:
    def __init__(self, path: Path, fps: int, crf: int = 20, preset: str = "medium", threads: int = 4):
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-threads", str(threads), "-movflags", "+faststart", str(path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.n = 0

    def write(self, rgb: np.ndarray):
        assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8
        self.p.stdin.write(np.ascontiguousarray(rgb).tobytes())
        self.n += 1

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed")


def _crossfade(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return (a.astype(np.float32) * (1 - k) + b.astype(np.float32) * k).astype(np.uint8)


def render(run_dir, out=None, speed: float | None = None, target_s: float = 90.0, slow: float = 1.0, fps: int = 30,
           feed: str = "auto", title_s: float = 3.0, end_s: float = 5.0, stills_dir=None, gt_boxes: bool = False,
           crf: int = 20, threads: int = 4, t_end: float | None = None) -> dict:
    t_wall = time.perf_counter()
    R = load_run(run_dir)
    out = Path(out) if out else Path(run_dir) / "demo.mp4"
    stills_dir = Path(stills_dir) if stills_dir else out.parent / "stills"
    rnd = Renderer(R, feed=feed, gt_boxes=gt_boxes)
    T = min(R.t_end, t_end) if t_end else R.t_end
    rnd.t_cut = T if t_end else None
    wins = slow_windows(R)
    base = speed if speed else auto_speed(T, wins, slow, target_s - title_s - end_s)
    times = sim_times(T, fps, base, wins, slow)
    caps = [c for c in build_captions(R) if c.t_sim <= T]
    schedule_captions(caps, times, fps, offset_s=title_s)

    # stills: a search moment, the fault, the re-split, the end state (video frame indices into `times`)
    def k_of_caption(key, extra=1.5):
        for c in caps:
            if c.key == key or c.key.startswith(key):
                return int(round((c.v_start - title_s + extra) * fps))
        return None
    stills = {}
    k_search = k_of_caption("first_detection")
    if k_search is None:
        tf = min(rnd.fail.values()) if rnd.fail else R.t_end
        k_search = int(np.searchsorted(times, 0.55 * tf))
    stills["01_search"] = k_search
    k = k_of_caption("fail_")
    if k is not None:
        stills["02_scout_lost"] = k
    k = k_of_caption("reassigned", 2.0)
    if k is not None:
        stills["03_area_resplit"] = k
    stills["04_mission_end"] = len(times) - 1
    stills = {n: min(max(k, 0), len(times) - 1) for n, k in stills.items()}
    stills_dir.mkdir(parents=True, exist_ok=True)

    enc = Encoder(out, fps, crf=crf, threads=threads)
    title = rnd.card("title")
    n_title, n_end = int(round(title_s * fps)), int(round(end_s * fps))
    first = None
    for i in range(n_title):
        enc.write(title)
    last = None
    for k, t in enumerate(times):
        v_now = title_s + k / fps
        sp = slow if any(a <= t < b for a, b in wins) else base
        fr = rnd.frame(float(t), v_now, sp, caps)
        if k < 10 and n_title:
            fr = _crossfade(title, fr, (k + 1) / 10)
        enc.write(fr)
        for n, kk in stills.items():
            if kk == k:
                Image.fromarray(fr).save(stills_dir / f"{n}.png")
        last = fr
    end = rnd.card("end")
    for i in range(n_end):
        enc.write(_crossfade(last, end, min(1.0, (i + 1) / 12)) if i < 12 else end)
    enc.close()
    Image.fromarray(end).save(stills_dir / "05_summary.png")
    info = {"out": str(out), "frames": enc.n, "fps": fps, "duration_s": enc.n / fps, "base_speed": round(base, 3),
            "slow_speed": slow, "slow_windows": wins, "feed_scout": rnd.feed, "sim_end_s": R.t_end,
            "has_detections": R.has_detections, "photo": rnd.photo_ok, "stills": sorted(str(stills_dir / f"{n}.png")
                                                                                       for n in list(stills) + ["05_summary"]),
            "captions": [(round(c.t_sim, 1), round(c.v_start, 1), c.text) for c in caps],
            "render_wall_s": round(time.perf_counter() - t_wall, 1)}
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", help="output MP4 (default <run_dir>/demo.mp4)")
    ap.add_argument("--speed", type=float, help="playback speed-up (default: chosen so the clip is about --target-s)")
    ap.add_argument("--target-s", type=float, default=90.0, help="target clip length in seconds when --speed is unset")
    ap.add_argument("--slow", type=float, default=1.0, help="speed inside the scout-fault window (1 = real time)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--feed", default="auto", help="scout whose camera is shown (auto, s0, s1, s2)")
    ap.add_argument("--title-s", type=float, default=3.0)
    ap.add_argument("--end-s", type=float, default=5.0)
    ap.add_argument("--stills-dir", help="default <out dir>/stills")
    ap.add_argument("--gt-boxes", action="store_true", help="also draw true victim boxes (thin white) in the feed")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--t-end", type=float, help="end the clip at this sim time (the end card says so)")
    a = ap.parse_args(argv)
    info = render(a.run_dir, out=a.out, speed=a.speed, target_s=a.target_s, slow=a.slow, fps=a.fps, feed=a.feed,
                  title_s=a.title_s, end_s=a.end_s, stills_dir=a.stills_dir, gt_boxes=a.gt_boxes, crf=a.crf,
                  threads=a.threads, t_end=a.t_end)
    import json
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
