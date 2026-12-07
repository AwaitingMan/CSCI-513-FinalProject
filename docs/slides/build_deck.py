"""Build the 10-minute talk deck: docs/slides/deck.pptx (16:9), plus docs/slides/numbers.json.

    .venv/bin/python docs/slides/build_deck.py
    .venv/bin/python docs/slides/render_preview.py      # PNG preview of every slide -> docs/slides/preview/

Rules this script follows (CLAUDE.md, docs/TARGETS.md section 4):
  * Every result number on a slide is read here from a results file. Nothing is typed by hand. Each number
    and its source file go into numbers.json next to the deck.
  * A missing file or figure becomes a clearly marked "PENDING: ..." box. Nothing is invented.
  * Design parameters shown on slides (camera, noise, thresholds, spec bounds) are imported from the code
    (swarm.interfaces, swarm.formal.specs, swarm/experiments/config.toml), not retyped.
  * Speaker notes come from the "Speaker notes" blocks in docs/slides/outline.md (one source of truth).

Test hooks (never use them for the real deck): --matrix, --falsification, --test-eval, --val-eval point the
script at other files so the layout can be checked with sample data; --out writes somewhere else.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
import statistics
import sys
import tomllib
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

# ------------------------------------------------------------------------------------------------ theme
FONT = "Arial"
MONO = "Courier New"
BG = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1B, 0x24, 0x30)        # main text
MUTED = RGBColor(0x55, 0x60, 0x6E)      # secondary text
ACCENT = RGBColor(0x9B, 0x1B, 0x1B)     # USC-like cardinal, used sparingly
PANEL = RGBColor(0xF2, 0xF3, 0xF5)      # light panel fill
PANEL_LINE = RGBColor(0xD5, 0xD9, 0xDF)
ACCENT_PANEL = RGBColor(0xFB, 0xEF, 0xEF)
PEND_FILL = RGBColor(0xF7, 0xF7, 0xF4)
PEND_LINE = RGBColor(0x9A, 0xA3, 0xAE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

TITLE_PT = 36
BODY_PT = 24
SMALL_PT = 20      # smallest size used for any content text
PAGE_PT = 14       # slide number only

SW, SH = 13.333, 7.5
MX = 0.6           # side margin, inches
CONTENT_Y = 1.75

# Team names: read from the "Team:" line of README.md (written by the team). No line -> PENDING box.
_team = re.search(r"^Team: (.+?)\.?$", (ROOT / "README.md").read_text(), re.M) if (ROOT / "README.md").exists() else None
TEAM = [t.strip() for t in _team.group(1).split(",")] if _team else None

FIG_PATTERNS = {   # first match wins; the fixed names from `make figures` come first
    "detector": ["results/figures/07a_detector_pr.png", "results/figures/*pr_curve*.png", "results/figures/*precision_recall*.png",
                 "results/figures/*detector*.png", "results/figures/*heridal*.png", "results/figures/*detection*.png"],
    "geotag": ["results/figures/*geotag_mc*.png", "results/figures/*geotag*.png"],
    "coverage": ["results/figures/08a_eval_coverage.png", "results/figures/*coverage*.png", "results/plots/coverage_curves.png"],
}
STILLS = {"search": "runs/demo/stills/01_search.png", "resplit": "runs/demo/stills/03_area_resplit.png"}


# ------------------------------------------------------------------------------------------------ provenance
class Numbers:
    """Every number shown on a slide, with its source file (written to numbers.json)."""

    def __init__(self):
        self.items: list[dict] = []

    def add(self, slide: int, what: str, value, source: str, shown: str):
        self.items.append({"slide": slide, "what": what, "value": value, "source": source, "shown": shown})
        return shown


NUM = Numbers()
PENDING: list[dict] = []


def rel(p: Path | str) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def jload(p: Path):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def csv_rows(p: Path) -> list[dict] | None:
    if not Path(p).exists():
        return None
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


def first_match(patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(glob.glob(str(ROOT / pat)))
        if hits:
            return Path(hits[0])
    return None


RULE_LABEL = {"separation": "Separation", "nfz": "No-fly zone", "coverage_tmax": "Coverage",
              "coverage_fault": "Coverage, faults", "reassign": "Reassignment", "detection": "Failure detection",
              "comms_recovery": "Comms recovery", "no_false_failure": "No false failure", "reassign_event": "Reassign (event)"}
# One-line plain-language cause per root-cause class named in results/falsification_summary.md (classify() in
# swarm/formal/falsify_report.py). Only classes the summary lists for a falsified rule are shown.
CAUSE_TEXT = {
    "nfz_failed_drifting_scout": "the failed scout flies home through it; nothing can command a dead drone "
                                 "(fix: onboard geofence)",
    "detect_masked_by_blackout": "the scout dies during a radio blackout, so it cannot be seen yet: a limit of the "
                                 "rule, not a controller bug",
}


def root_causes(md: Path) -> dict[str, list[str]]:
    """spec -> root-cause classes, from the first 'Root causes' table of falsification_summary.md."""
    out: dict[str, list[str]] = {}
    if not md.exists():
        return out
    t = md.read_text()
    m = re.search(r"^## Root causes\n(.*?)(?=^## )", t, re.S | re.M)
    for line in (m.group(1) if m else "").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0] not in ("spec", "") and not set(cells[0]) <= set("-"):
            out.setdefault(cells[0], []).append(cells[1])
    return out


def eval_counts(md: Path) -> dict | None:
    """Violating-evaluation counts before/after the fix, from falsification_before_after.md."""
    if not md.exists():
        return None
    t = md.read_text()
    m = re.search(r"from `([^`]+)/summary\.csv` \(before\) and `([^`]+)/summary\.csv` \(after\)", t)
    if not m:
        return None
    out = {}
    for key, run in (("before", m.group(1)), ("after", m.group(2))):
        lm = re.search(rf"^- {re.escape(run)}: (\d+) evaluations[^;]*;(.*)$", t, re.M)
        if not lm:
            return None
        d = {"total": int(lm.group(1))}
        for spec, cnt in re.findall(r"(\w+): min [-0-9.e]+, violating evals (\d+)", lm.group(2)):
            d[spec] = int(cnt)
        out[key] = d
    return out


# ------------------------------------------------------------------------------------------------ primitives
def _rgb(run_or_font, color: RGBColor):
    run_or_font.color.rgb = color


def set_bullet(paragraph, indent_in: float = 0.34, char: str = "•", color: RGBColor = ACCENT):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(indent_in))))
    pPr.set("indent", str(-Emu(Inches(indent_in))))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    srgb = etree.SubElement(buClr, qn("a:srgbClr"))
    srgb.set("val", str(color))
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", FONT)
    buChar = etree.SubElement(pPr, qn("a:buChar"))
    buChar.set("char", char)


def text(slide, x, y, w, h, paras, size=BODY_PT, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullets=False, space_after=10, font=FONT, fill=None, line=None,
         margin=0.05, line_spacing=None):
    """paras: list of paragraphs; a paragraph is a str or a list of runs (text, {size,bold,color,font})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is not None:
        tb.fill.solid()
        tb.fill.fore_color.rgb = fill
    if line is not None:
        tb.line.color.rgb = line
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        if line_spacing:
            p.line_spacing = line_spacing
        runs = [(para, {})] if isinstance(para, str) else para
        for t, st in runs:
            r = p.add_run()
            r.text = t
            r.font.name = st.get("font", font)
            r.font.size = Pt(st.get("size", size))
            r.font.bold = st.get("bold", bold)
            _rgb(r.font, st.get("color", color))
        if bullets:
            set_bullet(p)
    return tb


def rect(slide, x, y, w, h, fill=PANEL, line=None, dash=False, rounded=False, line_w=1.25):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.08
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_w)
        if dash:
            ln = shp.line._get_or_add_ln()
            pd = etree.SubElement(ln, qn("a:prstDash"))
            pd.set("val", "dash")
    shp.shadow.inherit = False
    shp.text_frame.text = ""
    return shp


def seg(slide, x1, y1, x2, y2, color=MUTED, width=2.25, head=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if head:
        ln = c.line._get_or_add_ln()
        te = etree.SubElement(ln, qn("a:tailEnd"))
        te.set("type", "triangle")
        te.set("w", "med")
        te.set("h", "med")
    return c


def path(slide, pts, color=MUTED, width=2.25):
    """Polyline with an arrowhead on the last segment."""
    for i in range(len(pts) - 1):
        seg(slide, *pts[i], *pts[i + 1], color=color, width=width, head=(i == len(pts) - 2))


def picture_fit(slide, img: Path, x, y, w, h, align="center"):
    iw, ih = Image.open(img).size
    s = min(w / iw, h / ih)
    dw, dh = iw * s, ih * s
    ox = x + (w - dw) / 2 if align == "center" else x
    oy = y + (h - dh) / 2
    slide.shapes.add_picture(str(img), Inches(ox), Inches(oy), Inches(dw), Inches(dh))
    return ox, oy, dw, dh


def pending(slide, x, y, w, h, label, slide_no, size=SMALL_PT):
    rect(slide, x, y, w, h, fill=PEND_FILL, line=PEND_LINE, dash=True)
    text(slide, x + 0.2, y, w - 0.4, h, [[("PENDING: ", {"bold": True, "color": ACCENT}), (label, {})]],
         size=size, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    PENDING.append({"slide": slide_no, "what": label})


def figure_or_pending(slide, key, x, y, w, h, label, slide_no):
    p = first_match(FIG_PATTERNS[key])
    if p is None:
        pending(slide, x, y, w, h, label, slide_no)
        return None
    picture_fit(slide, p, x, y, w, h)
    NUM.add(slide_no, f"figure:{key}", rel(p), rel(p), "image")
    return p


def still_or_pending(slide, key, x, y, w, h, slide_no):
    p = ROOT / STILLS[key]
    if not p.exists():
        pending(slide, x, y, w, h, f"demo still {STILLS[key]} (from make demo)", slide_no)
        return None
    box = picture_fit(slide, p, x, y, w, h)
    rect(slide, *box, fill=None, line=PANEL_LINE, line_w=1.0)
    NUM.add(slide_no, f"still:{key}", rel(p), rel(p), "image")
    return box


def table(slide, x, y, col_w, rows, row_h=0.52, size=SMALL_PT, header_fill=INK, fonts=None, header_h=None,
          row_hs=None, left_cols=(0,)):
    """rows[0] is the header. col_w in inches. fonts: optional per-column font names."""
    nr, nc = len(rows), len(rows[0])
    header_h = header_h or row_h
    hs = row_hs or [header_h] + [row_h] * (nr - 1)
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)), Inches(sum(hs)))
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i in range(nr):
        tbl.rows[i].height = Inches(hs[i])
        for j in range(nc):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if i == 0 else (WHITE if i % 2 else PANEL)
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(rows[i][j])
            r.font.size = Pt(size)
            r.font.bold = i == 0 or bool(fonts and fonts[j] == MONO)
            r.font.name = (fonts[j] if fonts and i > 0 else FONT)
            _rgb(r.font, WHITE if i == 0 else INK)
    return gt


def new_slide(prs, section: str | None, title: str, n: int, notes: str):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    if section:
        rect(s, MX, 0.42, 0.09, 0.36, fill=ACCENT)
        text(s, MX + 0.2, 0.36, 8.0, 0.46, [section], size=SMALL_PT, color=ACCENT, bold=True, margin=0.02)
    if title:
        text(s, MX, 0.8, SW - 2 * MX, 0.85, [title], size=TITLE_PT, bold=True, margin=0.02)
    text(s, SW - 1.2, SH - 0.5, 0.8, 0.35, [str(n)], size=PAGE_PT, color=MUTED, align=PP_ALIGN.RIGHT,
         margin=0.0)
    s.notes_slide.notes_text_frame.text = notes
    return s


# ------------------------------------------------------------------------------------------------ notes
def load_notes(outline: Path) -> dict[int, str]:
    notes, cur, grab = {}, None, False
    for line in outline.read_text().splitlines():
        m = re.match(r"^## Slide (\d+)\b", line)
        if m:
            cur, grab = int(m.group(1)), False
            notes[cur] = []
            continue
        if line.startswith("## ") or line.strip() == "---":
            grab = False
            continue
        if cur is not None and line.strip() == "**Speaker notes:**":
            grab = True
            continue
        if grab and cur is not None:
            if line.startswith("- "):
                notes[cur].append(line[2:].strip())
            elif line.startswith("  ") and notes[cur]:
                notes[cur][-1] += " " + line.strip()
    return {k: "\n".join(f"- {b}" for b in v) for k, v in notes.items()}


# ------------------------------------------------------------------------------------------------ data
def load_params() -> dict:
    """Design parameters from the code and config (not results)."""
    from swarm.coordination.params import CoordParams
    from swarm.formal import specs as S
    from swarm.interfaces import CameraSpec, CommsConfig, NoiseProfile, ScenarioConfig

    cam, noise, comms, sc = CameraSpec(), NoiseProfile(), CommsConfig(), ScenarioConfig(seed=0)
    cfg = tomllib.loads((ROOT / "swarm/experiments/config.toml").read_text())
    gsd = 2 * cam.survey_alt_m * math.tan(math.radians(cam.hfov_deg / 2)) / cam.width_px
    person_m = 1.7   # typical person length used in docs/PLAN.md section 2 (persons pasted at 1.5-1.8 m)
    forms = {s.id: s.formula for s in S.build_specs(S.MonitorParams(t_max_s=100.0, fault_level="high"), 200.0)}
    d_min = float(re.search(r"sep_\w+ >= ([0-9.]+)", forms["separation"]).group(1))
    assert d_min == sc.d_min_m == cfg["scenario"]["d_min_m"], "d_min disagrees between specs, interfaces, config"
    return {
        "cam": cam, "noise": noise, "comms": comms, "gsd": gsd, "person_px": person_m / gsd, "person_m": person_m,
        "d_min": d_min, "cov_goal": S.COVERAGE_GOAL, "reassign_s": S.REASSIGN_BOUND_S,
        "fault_factor": S.FAULT_DEADLINE_FACTOR, "match_r": sc.victim_match_radius_m,
        "high": cfg["failure_levels"]["high"], "lane_m": 2 * CoordParams().cover_r_m, "forms": forms,
    }


def matrix_summary(rows: list[dict]) -> dict:
    def col(r, *names):
        for n in names:
            if n in r and r[n] != "":
                return r[n]
        return ""

    from swarm.experiments.numbers import NAMED, evaluate_aggregate

    src = {"matrix": rows}
    out = {"n": len(rows), "levels": {}, "specs": {}}
    for lvl in ("none", "low", "high"):
        rs = [r for r in rows if r.get("failure_level") == lvl]
        if not rs:
            continue
        geo = [fnum(col(r, "geotag_err_median_m")) for r in rs]
        cok = [col(r, "coverage_ok") for r in rs]
        med = lambda v: statistics.median([x for x in v if not math.isnan(x)]) if any(
            not math.isnan(x) for x in v) else math.nan
        # pooled over runs (sum matched / sum true, sum matched / sum reported): the same definition as the
        # report's named numbers in swarm/experiments/numbers.py, so slide and report agree
        f = f"failure_level={lvl}"
        matched = evaluate_aggregate(f"sum(victim_matched | {f})", src)
        n_true = evaluate_aggregate(f"sum(victim_n_true | {f})", src)
        n_rep = evaluate_aggregate(f"sum(victim_n_reported | {f})", src)
        rec, pre = matched / n_true, (matched / n_rep if n_rep else math.nan)
        if lvl == "none":
            assert abs(rec - NAMED["coord1.recall_pooled"](src)) < 1e-12
            assert abs((1 - pre) - NAMED["coord1.false_victim_rate_pooled"](src)) < 1e-12
        out["levels"][lvl] = {"n": len(rs), "recall": rec, "precision": pre, "geo": med(geo),
                              "matched": matched, "n_true": n_true, "n_rep": n_rep,
                              "cov_ok": sum(1 for c in cok if str(c) in ("1", "1.0", "True")),
                              "cov_n": sum(1 for c in cok if str(c) != "")}
    groups = {"separation": ["separation"], "nfz": ["nfz"], "coverage": ["coverage_tmax", "coverage_fault"],
              "reassign": ["reassign"], "detection": ["detection"], "comms_recovery": ["comms_recovery"]}
    for name, sids in groups.items():
        n_app = n_pass = n_vac = 0
        rhos = []
        for r in rows:
            for sid in sids:
                st = r.get(f"status_{sid}", "")
                if not st or "(n/a)" in st or st in ("skipped", "missing"):
                    continue
                if st == "vacuous":
                    n_vac += 1
                    continue
                n_app += 1
                n_pass += st == "pass"
                v = fnum(r.get(f"rho_{sid}"))
                if not math.isnan(v):
                    rhos.append(v)
        if n_app or n_vac:
            out["specs"][name] = {"n_app": n_app, "n_pass": n_pass, "n_vac": n_vac,
                                  "min_rho": min(rhos) if rhos else math.nan}
    return out


def f2(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


# ------------------------------------------------------------------------------------------------ slides
def build(args) -> Path:
    notes = load_notes(HERE / "outline.md")
    P = load_params()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    src_ci = "swarm/interfaces.py"
    src_sp = "swarm/formal/specs.py"
    src_cfg = "swarm/experiments/config.toml"

    # 1 -------------------------------------------------------------- title
    n = 1
    s = new_slide(prs, None, None, n, notes.get(n, ""))
    rect(s, MX, 1.55, 0.12, 2.35, fill=ACCENT)
    text(s, MX + 0.4, 1.4, 11.6, 1.9,
         ["Finding people after a disaster with a drone team that checks its own safety rules"],
         size=40, bold=True, margin=0.02, line_spacing=1.05)
    text(s, MX + 0.4, 3.35, 11.6, 1.0,
         ["3 scout drones + 1 coordinator  ·  learned person detection  ·  STL monitoring and falsification"],
         size=BODY_PT, color=MUTED, margin=0.02)
    if TEAM:
        names = NUM.add(n, "team names", TEAM, "README.md (Team: line)", ", ".join(TEAM))
        text(s, MX + 0.4, 4.6, 11.6, 0.95, [names], size=SMALL_PT + 2, margin=0.02)
    else:
        pending(s, MX + 0.4, 4.6, 7.4, 0.8, "team member names (not confirmed in the repo)", n)
    text(s, MX + 0.4, 5.85, 11.6, 0.5,
         ["CSCI 513 Autonomous Cyber-Physical Systems  ·  USC  ·  Fall 2026"],
         size=SMALL_PT, color=MUTED, margin=0.02)

    # 2 -------------------------------------------------------------- motivation
    n = 2
    s = new_slide(prs, "Motivation", "After a disaster, every hour of searching counts", n, notes.get(n, ""))
    text(s, MX, CONTENT_Y + 0.15, 5.5, 4.6,
         ["Damaged ground is slow and unsafe to search on foot",
          "A camera drone sees a wide area from above",
          "One drone is a single point of failure; a team is not",
          "Rescuers act on what drones report, so errors cost time"],
         bullets=True, space_after=20)
    box = still_or_pending(s, "search", 6.45, CONTENT_Y + 0.15, 6.28, 3.55, n)
    text(s, 6.45, CONTENT_Y + 3.85, 6.28, 0.85,
         ["Our simulator over a real post-cyclone aerial photo (LINZ, Cyclone Gabrielle 2023, CC BY 4.0)"],
         size=SMALL_PT, color=MUTED, margin=0.02)

    # 3 -------------------------------------------------------------- problem I/O
    n = 3
    cam, noise = P["cam"], P["noise"]
    s = new_slide(prs, "Problem definition", "Inputs and outputs", n, notes.get(n, ""))
    y0, hh = CONTENT_Y + 0.2, 4.95
    rect(s, MX, y0, 4.75, hh, fill=PANEL, rounded=True)
    res = f"{cam.width_px}×{cam.height_px} px"
    NUM.add(n, "camera resolution", [cam.width_px, cam.height_px], src_ci, res)
    alt = NUM.add(n, "survey altitude m", cam.survey_alt_m, src_ci, f"{cam.survey_alt_m:g} m")
    text(s, MX + 0.25, y0 + 0.2, 4.3, 0.5, ["Inputs"], size=BODY_PT, bold=True, color=ACCENT, margin=0.02)
    text(s, MX + 0.25, y0 + 0.85, 4.35, hh - 1.0,
         ["Map of the area, with no-fly zones",
          "3 scout drones + 1 coordinator",
          f"Downward camera frames, {res}, from {alt}",
          "Noisy position and attitude estimates",
          "Radio that loses and delays messages"],
         size=SMALL_PT, bullets=True, space_after=12)
    cx = 6.03
    rect(s, cx, y0 + 1.25, 1.3, 2.1, fill=WHITE, line=ACCENT, dash=True, rounded=True, line_w=2.0)
    text(s, cx, y0 + 1.25, 1.3, 2.1, ["?"], size=54, bold=True, color=ACCENT, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, cx - 0.55, y0 + 3.5, 2.4, 0.9, ["search policy", "(next section)"], size=SMALL_PT, color=MUTED,
         align=PP_ALIGN.CENTER, space_after=0)
    seg(s, MX + 4.75 + 0.08, y0 + hh / 2 - 0.0, cx - 0.08, y0 + hh / 2, color=INK, width=3, head=True)
    ox = 8.0
    seg(s, cx + 1.3 + 0.08, y0 + hh / 2, ox - 0.08, y0 + hh / 2, color=INK, width=3, head=True)
    rect(s, ox, y0, SW - MX - ox, hh, fill=PANEL, rounded=True)
    text(s, ox + 0.25, y0 + 0.2, 4.3, 0.5, ["Outputs"], size=BODY_PT, bold=True, color=ACCENT, margin=0.02)
    text(s, ox + 0.25, y0 + 0.85, SW - MX - ox - 0.45, hh - 1.0,
         ["Victim positions, each with a confidence",
          "Which area was searched, and when",
          "Log of every drone's state every 0.1 s"],
         size=SMALL_PT, bullets=True, space_after=12)

    # 4 -------------------------------------------------------------- objectives / constraints / assumptions
    n = 4
    s = new_slide(prs, "Problem definition", "What good means, and what must never happen", n, notes.get(n, ""))
    mr = NUM.add(n, "victim match radius m", P["match_r"], src_ci, f"{P['match_r']:g} m")
    cg = NUM.add(n, "coverage goal", P["cov_goal"], src_sp, f"{P['cov_goal'] * 100:g}%")
    dm = NUM.add(n, "d_min m", P["d_min"], src_sp + " / " + src_cfg, f"{P['d_min']:g} m")
    rs_ = NUM.add(n, "reassign bound s", P["reassign_s"], src_sp, f"{P['reassign_s']:g} s")
    ff = NUM.add(n, "fault deadline factor", P["fault_factor"], src_sp, f"{P['fault_factor']:g}")
    cols = [
        ("Objectives", [f"Find victims: high recall and precision (a report counts within {mr})",
                        f"Cover ≥ {cg} of the reachable area by deadline T_max"]),
        ("Constraints", [f"Drones stay ≥ {dm} apart",
                         "Never enter a no-fly zone",
                         f"A failed scout's area is reassigned within {rs_}",
                         f"With failures, coverage still met by {ff} × T_max"]),
        ("Assumptions", ["Simulation only; flat ground; known map",
                         "Perception sees camera frames and estimated pose only",
                         "Scouts can fail silently; the radio can drop"]),
    ]
    cw, gap = 3.85, 0.29
    for i, (hd, items) in enumerate(cols):
        x = MX + i * (cw + gap)
        rect(s, x, CONTENT_Y + 0.15, cw, 4.95, fill=ACCENT_PANEL if hd == "Constraints" else PANEL, rounded=True)
        text(s, x + 0.22, CONTENT_Y + 0.3, cw - 0.4, 0.55, [hd], size=BODY_PT, bold=True, color=ACCENT, margin=0.02)
        text(s, x + 0.22, CONTENT_Y + 0.95, cw - 0.4, 4.0, items, size=SMALL_PT, bullets=True, space_after=14)

    # 5 -------------------------------------------------------------- why hard
    n = 5
    s = new_slide(prs, "Problem definition", "Why this is hard", n, notes.get(n, ""))
    mc = jload(ROOT / "swarm/perception/results/geotag_mc.json")
    gn = NUM.add(n, "GNSS sigma per axis m", noise.gnss_sigma_xy_m, src_ci, f"{noise.gnss_sigma_xy_m:.1f} m")
    if mc:
        med = NUM.add(n, "single-sighting geotag error median m (MC, simulation)", mc["median_error_m"],
                      "swarm/perception/results/geotag_mc.json", f"{mc['median_error_m']:.1f} m")
        unc = f"GPS error {gn} per axis, drifting slowly; one sighting lands {med} off (median, simulation)"
    else:
        unc = f"GPS error {gn} per axis, drifting slowly"
        PENDING.append({"slide": n, "what": "geotag_mc.json"})
    px = NUM.add(n, "person length px (derived: 1.7 m / GSD)", round(P["person_px"], 1),
                 src_ci + " (CameraSpec)", f"about {P['person_px']:.0f} px")
    hi = P["high"]
    loss = NUM.add(n, "high-level packet loss", hi["loss"], src_cfg, f"{hi['loss'] * 100:g}%")
    blk = NUM.add(n, "high-level blackout s", hi["blackout_len_s"], src_cfg, f"{hi['blackout_len_s']:g} s")
    tiles = [
        ("Uncertainty", unc),
        ("Tiny targets", f"A {P['person_m']:g} m person is {px} long in a {res} frame from {alt}"),
        ("Unreliable network, failures", f"Up to {loss} packet loss, a {blk} radio blackout, a scout dies mid-mission"),
        ("Integration", "A detector error becomes a wrong tag, a wasted trip, late coverage; the rules must hold for the whole loop"),
    ]
    tw, th = 5.92, 2.3
    for i, (hd, body) in enumerate(tiles):
        x = MX + (i % 2) * (tw + 0.29)
        y = CONTENT_Y + 0.15 + (i // 2) * (th + 0.3)
        rect(s, x, y, tw, th, fill=PANEL, rounded=True)
        rect(s, x, y + 0.25, 0.08, th - 0.5, fill=ACCENT)
        text(s, x + 0.3, y + 0.18, tw - 0.5, 0.55, [hd], size=BODY_PT, bold=True, margin=0.02)
        text(s, x + 0.3, y + 0.78, tw - 0.5, th - 0.9, [body], size=SMALL_PT + 2, color=INK, margin=0.02)

    # 6 -------------------------------------------------------------- architecture
    n = 6
    s = new_slide(prs, "Solution approach", "One closed loop, checked by formal monitors", n, notes.get(n, ""))
    bw, bh, g = 2.65, 1.4, 0.5
    xs = [MX + i * (bw + g) for i in range(4)]
    y1 = 2.25
    row1 = [("Simulator", "real photo, cameras, faults"), ("Scout perception", "detect + geotag"),
            ("Radio", "loss, delay, range"), ("Coordinator", "fuse, plan, assign, heartbeat")]
    for x, (t1, t2) in zip(xs, row1):
        rect(s, x, y1, bw, bh, fill=PANEL, line=PANEL_LINE, rounded=True)
        text(s, x + 0.1, y1 + 0.1, bw - 0.2, bh - 0.2, [[(t1, {"bold": True, "size": 22})], [(t2, {})]],
             size=SMALL_PT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=2)
    for i in range(3):
        seg(s, xs[i] + bw + 0.04, y1 + bh / 2, xs[i + 1] - 0.04, y1 + bh / 2, color=INK, width=2.5, head=True)
    # tasks back over the top
    ytop = 1.95
    c_mid, s_mid = xs[3] + bw / 2, xs[0] + bw / 2
    seg(s, c_mid, y1, c_mid, ytop, color=ACCENT, width=2.5)
    seg(s, c_mid, ytop, s_mid, ytop, color=ACCENT, width=2.5)
    seg(s, s_mid, ytop, s_mid, y1 - 0.03, color=ACCENT, width=2.5, head=True)
    text(s, 4.9, ytop - 0.24, 3.55, 0.46, ["tasks back to the scouts"], size=SMALL_PT, color=ACCENT,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, fill=BG, margin=0.02)
    # row 2
    y2 = 4.75
    rect(s, xs[0], y2, bw, bh, fill=ACCENT_PANEL, line=ACCENT, rounded=True)
    text(s, xs[0] + 0.1, y2 + 0.1, bw - 0.2, bh - 0.2, [[("Falsifier", {"bold": True, "size": 22})],
                                                         [("picks faults, wind, timing", {})]],
         size=SMALL_PT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=2)
    rect(s, xs[1], y2, bw, bh, fill=PANEL, line=PANEL_LINE, rounded=True)
    text(s, xs[1] + 0.1, y2 + 0.1, bw - 0.2, bh - 0.2, [[("Trace", {"bold": True, "size": 22})],
                                                         [("every drone, 10 Hz", {})]],
         size=SMALL_PT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=2)
    w2 = bw * 2 + g
    rect(s, xs[2], y2, w2, bh, fill=ACCENT_PANEL, line=ACCENT, rounded=True)
    text(s, xs[2] + 0.1, y2 + 0.1, w2 - 0.2, bh - 0.2, [[("STL monitors", {"bold": True, "size": 22})],
                                                         [("robustness ρ per rule, every run", {})]],
         size=SMALL_PT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=2)
    # simulator -> trace (elbow), trace -> monitors, monitors -> falsifier (under), falsifier -> simulator (up)
    sx2 = xs[0] + bw * 0.72
    path(s, [(sx2, y1 + bh), (sx2, 4.2), (xs[1] + bw / 2, 4.2), (xs[1] + bw / 2, y2 - 0.03)], color=INK, width=2.5)
    seg(s, xs[1] + bw + 0.04, y2 + bh / 2, xs[2] - 0.04, y2 + bh / 2, color=INK, width=2.5, head=True)
    yb = 6.5
    path(s, [(xs[2] + w2 / 2, y2 + bh), (xs[2] + w2 / 2, yb), (xs[0] + bw / 2, yb), (xs[0] + bw / 2, y2 + bh + 0.03)],
         color=ACCENT, width=2.5)
    text(s, 4.2, yb - 0.24, 3.9, 0.46, ["ρ to minimise"], size=SMALL_PT, color=ACCENT,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, fill=BG, margin=0.02)
    fx = xs[0] + bw * 0.28
    seg(s, fx, y2, fx, y1 + bh + 0.03, color=ACCENT, width=2.5, head=True)

    # 7 -------------------------------------------------------------- perception
    n = 7
    s = new_slide(prs, "Solution approach", "Perception: detect, geotag, fuse", n, notes.get(n, ""))
    from swarm.perception.geotag import CHI2_2DOF_99
    chi = NUM.add(n, "chi-square 2 dof 99% gate", CHI2_2DOF_99, "swarm/perception/geotag.py", f"{CHI2_2DOF_99:.2f}")
    steps = [
        ("1  Detect", "YOLO11n trained on real drone photos (HERIDAL); threshold set on validation photos"),
        ("2  Geotag", "Ray through the pixel meets the ground; covariance Σ = J Σ_pose Jᵀ"),
        ("3  Fuse", f"Same person if Mahalanobis d² ≤ {chi} (χ², 99%); then Kalman update and log-odds confidence"),
    ]
    for i, (hd, body) in enumerate(steps):
        y = CONTENT_Y + 0.15 + i * 1.38
        text(s, MX, y, 6.7, 0.5, [hd], size=BODY_PT, bold=True, color=ACCENT, margin=0.02)
        text(s, MX + 0.42, y + 0.5, 6.3, 0.85, [body], size=SMALL_PT, margin=0.02)
    figure_or_pending(s, "geotag", 7.6, CONTENT_Y + 0.15, 5.13, 3.9,
                      "geotag Monte Carlo figure (from make figures)", n)
    if mc:
        fr = NUM.add(n, "MC fraction inside 95% ellipse", mc["frac_inside_95_ellipse"],
                     "swarm/perception/results/geotag_mc.json", f"{mc['frac_inside_95_ellipse'] * 100:.1f}%")
        nt = NUM.add(n, "MC trials", mc["n_trials"], "swarm/perception/results/geotag_mc.json", f"{mc['n_trials']:,}")
        text(s, MX, 6.2, SW - 2 * MX, 0.55,
             [[("Covariance check: ", {"bold": True}),
               (f"{fr} of {nt} Monte Carlo sightings fall inside the 95% ellipse (simulation)", {})]],
             size=SMALL_PT, color=INK, margin=0.02)

    # 8 -------------------------------------------------------------- coordination
    n = 8
    comms = P["comms"]
    s = new_slide(prs, "Solution approach", "Coordination and failure recovery", n, notes.get(n, ""))
    hz = NUM.add(n, "telemetry/heartbeat Hz", comms.telemetry_hz, src_ci, f"{comms.telemetry_hz:g} Hz")
    to = NUM.add(n, "heartbeat timeout s", comms.heartbeat_timeout_s, src_ci, f"{comms.heartbeat_timeout_s:g} s")
    ln = NUM.add(n, "lane spacing m (2 x cover_r_m)", P["lane_m"], "swarm/coordination/params.py", f"{P['lane_m']:g} m")
    text(s, MX, CONTENT_Y + 0.15, 5.75, 4.9,
         [f"Balanced regions, one per scout; lawnmower lanes {ln} apart",
          "Confirmation visits assigned optimally (Hungarian)",
          f"Heartbeat {hz}; silent {to} → declared failed → area re-split at once",
          "Barrier filter keeps drones apart, using local sensing, not radio"],
         size=SMALL_PT + 2, bullets=True, space_after=18)
    box = still_or_pending(s, "resplit", 6.6, CONTENT_Y + 0.15, 6.13, 3.45, n)
    text(s, 6.6, CONTENT_Y + 3.75, 6.13, 0.85, ["Demo run (simulation): a scout is lost and its area is re-split"],
         size=SMALL_PT, color=MUTED, margin=0.02)

    # 9 -------------------------------------------------------------- formal reasoning
    n = 9
    s = new_slide(prs, "Solution approach  ·  formal reasoning", "Safety rules as Signal Temporal Logic",
                  n, notes.get(n, ""))
    fm = P["forms"]
    assert f">= {P['d_min']}" in fm["separation"] and "nfz_sd_" in fm["nfz"]
    assert f"orphan_age <= {P['reassign_s']}" in fm["reassign"] and f"cov >= {P['cov_goal']}" in fm["coverage_tmax"]
    NUM.add(n, "spec formulas (display form of build_specs output)", {k: fm[k] for k in
            ("separation", "nfz", "coverage_tmax", "reassign")}, src_sp, "formulas")
    rows = [["Rule", "STL formula (RTAMT)", "ρ unit"],
            ["Separation", f"always( sep_ij >= {P['d_min']:g} )  all 6 pairs", "m"],
            ["No-fly zone", "always( nfz_sd >= 0 )  every drone", "m"],
            ["Coverage", f"eventually[0:T_max]( cov >= {P['cov_goal']:g} )", "fraction"],
            ["Reassignment", f"always( orphan_age <= {P['reassign_s']:g} )", "s"]]
    table(s, MX, CONTENT_Y + 0.1, [2.55, 7.55, 2.03], rows, row_h=0.56,
          fonts=[FONT, MONO, FONT])
    lines = [("How  ", "robustness ρ is a signed margin: ρ > 0 holds, ρ < 0 broken, by how much"),
             ("Where  ", "monitored on every run's 10 Hz trace; numpy re-computes every value"),
             ("Why  ", "margins expose near misses; a falsifier searches for the worst case, random search as baseline")]
    text(s, MX, CONTENT_Y + 3.15, SW - 2 * MX, 2.3,
         [[(a, {"bold": True, "color": ACCENT}), (b, {})] for a, b in lines], size=SMALL_PT + 2, space_after=12)

    # 10 ------------------------------------------------------------- novelty
    n = 10
    s = new_slide(prs, "Solution approach  ·  novelty", "What is new, to our knowledge", n, notes.get(n, ""))
    lw = 5.6
    rect(s, MX, CONTENT_Y + 0.15, lw, 4.95, fill=PANEL, rounded=True)
    text(s, MX + 0.25, CONTENT_Y + 0.3, lw - 0.5, 0.55, ["Pieces that exist"], size=BODY_PT, bold=True,
         color=MUTED, margin=0.02)
    text(s, MX + 0.25, CONTENT_Y + 0.95, lw - 0.45, 4.1,
         [[("Aerial SAR person data: ", {"bold": True}), ("HERIDAL (Božić-Štulić et al. 2019)", {})],
          [("STL to plan drone paths: ", {"bold": True}), ("Fly-by-Logic (Pant et al. 2018)", {})],
          [("Fault-tolerant SAR swarm: ", {"bold": True}), ("Giacomossi et al. 2026", {})],
          [("Falsifying UAV missions: ", {"bold": True}), ("Tuncali et al. 2018", {})]],
         size=SMALL_PT, bullets=True, space_after=14)
    rx = MX + lw + 0.35
    rw = SW - MX - rx
    rect(s, rx, CONTENT_Y + 0.15, rw, 4.95, fill=ACCENT_PANEL, line=ACCENT, rounded=True)
    text(s, rx + 0.25, CONTENT_Y + 0.3, rw - 0.5, 0.55, ["Our combination"], size=BODY_PT, bold=True,
         color=ACCENT, margin=0.02)
    text(s, rx + 0.25, CONTENT_Y + 0.95, rw - 0.45, 2.9,
         ["Learned detection + geometric geotag + statistical fusion",
          "Coordinator–scout team with heartbeat failure recovery",
          "STL rules monitored on every run and falsification-tested"],
         size=SMALL_PT + 2, bullets=True, space_after=14)
    text(s, rx + 0.25, CONTENT_Y + 3.85, rw - 0.45, 1.1,
         ["Evaluated end to end under injected faults, which few SAR swarm works do (to our knowledge)"],
         size=SMALL_PT, bold=True, margin=0.02)

    # 11 ------------------------------------------------------------- detector results
    n = 11
    s = new_slide(prs, "Results and findings", "The detector on real photos it never saw", n, notes.get(n, ""))
    te_p = Path(args.test_eval)
    va_p = Path(args.val_eval)
    te, va = jload(te_p), jload(va_p)
    tiles_x = [MX + i * 2.4 for i in range(3)]
    dpath = Path(args.detector_csv)
    drows = {r["split"]: r for r in (csv_rows(dpath) or [])}
    if "test" in drows and "val" in drows:
        # committed results file (training/eval_person.py output); runs/*/metrics.json are not in git
        dt, dv, src = drows["test"], drows["val"], rel(dpath)
        assert dt["score_threshold"] == dv["score_threshold"], "test threshold must be the one chosen on val"
        cells = [("AP50", "ap50_voc"), ("Precision", "precision"), ("Recall", "recall")]
        for x, (lab, k) in zip(tiles_x, cells):
            v = fnum(dt[k])
            rect(s, x, CONTENT_Y + 0.15, 2.2, 1.95, fill=PANEL, rounded=True)
            shown = NUM.add(n, f"test {lab} ({k}, split=test)", v, src, f2(v))
            text(s, x, CONTENT_Y + 0.3, 2.2, 1.0, [shown], size=44, bold=True, color=ACCENT, align=PP_ALIGN.CENTER,
                 margin=0.02)
            text(s, x, CONTENT_Y + 1.35, 2.2, 0.6, [lab], size=SMALL_PT, color=MUTED, align=PP_ALIGN.CENTER, margin=0.02)
        imgs = NUM.add(n, "test images (images, split=test)", int(dt["images"]), src, dt["images"])
        gtb = NUM.add(n, "test people (gt_boxes, split=test)", int(dt["gt_boxes"]), src, dt["gt_boxes"])
        cf = NUM.add(n, "threshold (score_threshold, chosen on val)", fnum(dv["score_threshold"]), src,
                     f2(fnum(dv["score_threshold"])))
        text(s, MX, CONTENT_Y + 2.45, 6.95, 2.6,
             [f"{imgs} real test photos, {gtb} people; used once, at the end",
              f"Threshold {cf} fixed on validation photos first",
              "Real photos, not simulation"],
             size=SMALL_PT, bullets=True, space_after=12)
    elif te and va:
        conf = va.get("best_f1_conf")
        pk = f"precision@{conf}" if f"precision@{conf}" in te else next((k for k in te if k.startswith("precision@")), None)
        rk = pk.replace("precision@", "recall@") if pk else None
        cells = [("AP50", te.get("ap50_voc_allpoint")), ("Precision", te.get(pk)), ("Recall", te.get(rk))]
        for x, (lab, v) in zip(tiles_x, cells):
            rect(s, x, CONTENT_Y + 0.15, 2.2, 1.95, fill=PANEL, rounded=True)
            shown = NUM.add(n, f"test {lab}", v, rel(te_p), f2(v))
            text(s, x, CONTENT_Y + 0.3, 2.2, 1.0, [shown], size=44, bold=True, color=ACCENT, align=PP_ALIGN.CENTER,
                 margin=0.02)
            text(s, x, CONTENT_Y + 1.35, 2.2, 0.6, [lab], size=SMALL_PT, color=MUTED, align=PP_ALIGN.CENTER, margin=0.02)
        imgs = NUM.add(n, "test images", te.get("images"), rel(te_p), str(te.get("images")))
        gtb = NUM.add(n, "test people (boxes)", te.get("gt_boxes"), rel(te_p), str(te.get("gt_boxes")))
        cf = NUM.add(n, "threshold (val best-F1)", conf, rel(va_p), f2(fnum(conf)))
        text(s, MX, CONTENT_Y + 2.45, 6.95, 2.6,
             [f"{imgs} real test photos, {gtb} people; used once, at the end",
              f"Threshold {cf} fixed on validation photos first",
              "Real photos, not simulation"],
             size=SMALL_PT, bullets=True, space_after=12)
    else:
        missing = [rel(dpath)] + [rel(p) for p, d in ((te_p, te), (va_p, va)) if not d]
        pending(s, MX, CONTENT_Y + 0.15, 6.95, 4.9,
                "AP50, precision and recall on the held-out HERIDAL test photos (" + ", ".join(missing) + ")", n)
    figure_or_pending(s, "detector", 7.85, CONTENT_Y + 0.15, 4.88, 4.9,
                      "detector PR curve or examples (from make figures)", n)

    # 12 ------------------------------------------------------------- mission results
    n = 12
    s = new_slide(prs, "Results and findings", "Missions in simulation, held-out seeds", n, notes.get(n, ""))
    mpath = Path(args.matrix)
    mrows = csv_rows(mpath)
    ms = matrix_summary(mrows) if mrows else None
    if ms and ms["levels"]:
        hdr = ["Faults (runs)", "Recall", "Precision", "Geotag error", "Coverage met"]
        trs = [hdr]
        for lvl, L in ms["levels"].items():
            src = rel(mpath)
            trs.append([f"{lvl} ({NUM.add(n, f'{lvl} runs', L['n'], src, str(L['n']))})",
                        NUM.add(n, f"{lvl} pooled victim recall (sum victim_matched / sum victim_n_true)",
                                [L["recall"], L["matched"], L["n_true"]], src, f2(L["recall"])),
                        NUM.add(n, f"{lvl} pooled victim precision (sum victim_matched / sum victim_n_reported)",
                                [L["precision"], L["matched"], L["n_rep"]], src, f2(L["precision"])),
                        NUM.add(n, f"{lvl} median geotag err m", L["geo"], src, f2(L["geo"], 1) + " m"),
                        NUM.add(n, f"{lvl} coverage met", [L["cov_ok"], L["cov_n"]], src, f"{L['cov_ok']}/{L['cov_n']}")])
        rh, hh_ = 0.55, 0.95
        table(s, MX, CONTENT_Y + 0.15, [1.5, 1.05, 1.5, 1.35, 1.5], trs, row_h=rh, header_h=hh_)
        y = CONTENT_Y + 0.2 + hh_ + rh * (len(trs) - 1)
        text(s, MX, y, 6.9, 0.45, ["Recall, precision pooled over runs; geotag: median run"],
             size=SMALL_PT, color=MUTED, margin=0.02)
        lv = ms["levels"]
        drow = {r["split"]: r for r in (csv_rows(Path(args.detector_csv)) or [])}.get("test")
        if "none" in lv and drow:
            dr = NUM.add(n, "detector recall on real test photos (recall, split=test)", fnum(drow["recall"]),
                         rel(Path(args.detector_csv)), f2(fnum(drow["recall"])))
            text(s, MX, y + 0.5, 6.9, 0.8,
                 [[("Victim recall is low: ", {"bold": True}),
                   (f"{f2(lv['none']['recall'])} with no faults, though the detector finds {dr} of people "
                    "in real photos", {})]],
                 size=SMALL_PT, margin=0.02)
        if ms["specs"]:
            src = rel(mpath)
            parts = []
            for k, lab in (("separation", "separation"), ("nfz", "no-fly"), ("coverage", "coverage"),
                           ("reassign", "reassign"), ("detection", "failure detection")):
                if k in ms["specs"]:
                    d = ms["specs"][k]
                    parts.append(f"{lab} " + NUM.add(n, f"{k} held", [d["n_pass"], d["n_app"]], src,
                                                     f"{d['n_pass']}/{d['n_app']}"))
            para = [[("STL rules held: ", {"bold": True}), (", ".join(parts), {})]]
            d = ms["specs"].get("separation")
            if d and d["n_app"] and d["n_pass"] == d["n_app"]:
                b = 1 - 0.05 ** (1 / d["n_app"])
                bs_ = NUM.add(n, "separation Clopper-Pearson 95% upper bound (computed)", b, src, f"{b * 100:.1f}%")
                para.append(f"95% bound: P(separation violation) < {bs_} per run")
            text(s, MX, y + 1.35, 6.9, SH - 0.3 - (y + 1.35), para, size=SMALL_PT, space_after=4, margin=0.02)
    else:
        pending(s, MX, CONTENT_Y + 0.15, 6.9, 4.9,
                f"recall, precision, geotag error, coverage and STL pass counts per failure level ({rel(mpath)}, "
                "from make eval)", n)
    figure_or_pending(s, "coverage", 7.8, CONTENT_Y + 0.15, 4.93, 4.9,
                      "coverage-over-time figure (from make figures)", n)

    # 13 ------------------------------------------------------------- falsification on the fixed code
    n = 13
    s = new_slide(prs, "Results and findings  ·  formal reasoning", "Falsification on the final code: what still breaks",
                  n, notes.get(n, ""))
    fpath, ndpath = Path(args.falsification), Path(args.falsification_nodrift)
    frows, ndrows = csv_rows(fpath), csv_rows(ndpath)
    causes = root_causes(fpath.with_name("falsification_summary.md"))
    if frows:
        src = rel(fpath)
        budget = NUM.add(n, "falsification budget", frows[0].get("budget"), src, str(frows[0].get("budget")))
        ncamp = NUM.add(n, "campaigns per method", frows[0].get("n_campaigns"), src, str(frows[0].get("n_campaigns")))
        order = ["separation", "nfz", "coverage_tmax", "coverage_fault", "reassign", "detection", "comms_recovery",
                 "no_false_failure"]
        specs_present = [sp for sp in order if any(r["spec"] == sp for r in frows)]
        specs_present += sorted({r["spec"] for r in frows} - set(specs_present))
        trs, hs = [["Rule", "TPE", "Random", "Why it breaks (diagnosis)"]], [0.5]
        for sp in specs_present:
            cell, broken = {}, False
            for r in frows:
                if r["spec"] == sp:
                    m = r["method"].lower().replace("uniformrandom", "random")
                    cell[m] = NUM.add(n, f"{sp} {m} falsified (final code)", [r["n_falsified"], r["n_campaigns"]], src,
                                      f"{r['n_falsified']}/{r['n_campaigns']}")
                    broken |= int(r["n_falsified"]) > 0
            if not broken:
                why = "not falsified"
            else:
                cls = causes.get(sp, [])
                parts = [CAUSE_TEXT.get(c, f"{c}: see {rel(fpath.with_name('falsification_summary.md'))}") for c in cls] \
                    or [f"see {rel(fpath.with_name('falsification_summary.md'))}"]
                why = "; ".join(parts)
                if sp == "nfz" and ndrows:
                    nd = {r["method"].lower(): r for r in ndrows if r["spec"] == "nfz"}
                    if "tpe" in nd and "random" in nd:
                        a = NUM.add(n, "nfz tpe falsified, drift off", [nd["tpe"]["n_falsified"], nd["tpe"]["n_campaigns"]],
                                    rel(ndpath), f"{nd['tpe']['n_falsified']}/{nd['tpe']['n_campaigns']}")
                        b = NUM.add(n, "nfz random falsified, drift off",
                                    [nd["random"]["n_falsified"], nd["random"]["n_campaigns"]], rel(ndpath),
                                    f"{nd['random']['n_falsified']}/{nd['random']['n_campaigns']}")
                        why += f". Drift off: {a}, {b}"
            trs.append([RULE_LABEL.get(sp, sp), cell.get("tpe", "–"), cell.get("random", "–"), why])
            hs.append((1.24 if len(why) > 112 else 0.88) if broken else 0.44)
        table(s, MX, CONTENT_Y + 0.02, [2.45, 0.95, 1.35, 7.38], trs, row_hs=hs, left_cols=(0, 3))
        text(s, MX, CONTENT_Y + 0.06 + sum(hs), 11.2, 0.4,
             [f"Simulation \u00b7 {budget} sims per search, {ncamp} searches per method \u00b7 finding none is not a proof"],
             size=SMALL_PT, color=MUTED, margin=0.02)
    else:
        pending(s, MX, CONTENT_Y + 0.15, SW - 2 * MX, 4.9,
                f"searches that found a violation, per rule, with diagnosis ({rel(fpath)}, make falsify)", n)

    # 14 ------------------------------------------------------------- bugs found and fixed
    n = 14
    s = new_slide(prs, "Results and findings  ·  formal reasoning",
                  "Two real bugs found, fixed, re-falsified", n, notes.get(n, ""))
    bpath = Path(args.falsification_prefix)
    brows = csv_rows(bpath)
    ba_md = fpath.with_name("falsification_before_after.md")
    ev = eval_counts(ba_md)
    lw = 6.35
    if brows and frows and ev:
        def row(rows, sp, m):
            return next((r for r in rows if r["spec"] == sp and r["method"].lower() == m), None)
        sb, sa = row(brows, "separation", "tpe"), row(frows, "separation", "tpe")
        fb, fa = row(brows, "no_false_failure", "random"), row(frows, "no_false_failure", "random")
        bs, as_ = rel(bpath), rel(fpath)
        def frac(r, src, what):
            return NUM.add(n, what, [r["n_falsified"], r["n_campaigns"]], src, f"{r['n_falsified']}/{r['n_campaigns']}")
        def rho(v, src, what):
            v = float(v)
            return NUM.add(n, what, v, src, f"{v:+.2f} m".replace("-", "−"))
        trs = [["Rule · measure", "Before", "After"],
               ["Separation · TPE searches", frac(sb, bs, "sep tpe falsified before"),
                frac(sa, as_, "sep tpe falsified after")],
               ["Separation · worst ρ", rho(sb["min_best_robustness"], bs, "sep min best rho before"),
                rho(sa["min_best_robustness"], as_, "sep min best rho after")],
               ["Separation · violating sims",
                NUM.add(n, "sep violating evals before", ev["before"]["separation"], rel(ba_md), str(ev["before"]["separation"])),
                NUM.add(n, "sep violating evals after", ev["after"]["separation"], rel(ba_md), str(ev["after"]["separation"]))],
               ["False failure · random", frac(fb, bs, "no_false_failure random falsified before"),
                frac(fa, as_, "no_false_failure random falsified after")],
               ["False failure · violating sims",
                NUM.add(n, "nff violating evals before", ev["before"]["no_false_failure"], rel(ba_md),
                        str(ev["before"]["no_false_failure"])),
                NUM.add(n, "nff violating evals after", ev["after"]["no_false_failure"], rel(ba_md),
                        str(ev["after"]["no_false_failure"]))]]
        table(s, MX, CONTENT_Y + 0.1, [3.75, 1.3, 1.3], trs, row_h=0.5)
        tot = NUM.add(n, "evaluations per campaign set", ev["before"]["total"], rel(ba_md), f"{ev['before']['total']:,}")
        text(s, MX, CONTENT_Y + 0.2 + 3.0, lw, 0.5, [f"Sims: {tot} per code version (simulation)"],
             size=SMALL_PT, color=MUTED, margin=0.02)
        dmin_cex = P["d_min"] + float(sb["min_best_robustness"])
        gap = NUM.add(n, "closest approach before fix m (d_min + min best rho)", round(dmin_cex, 2), bs,
                      f"{dmin_cex:.2f} m")
    else:
        pending(s, MX, CONTENT_Y + 0.1, lw, 3.5, f"before/after table ({rel(bpath)}, {rel(fpath)}, {rel(ba_md)})", n)
        gap = None
    from swarm.coordination.params import CoordParams
    rs_m = NUM.add(n, "r_safe m (d_min + margin)", CoordParams().r_safe_m, "swarm/coordination/params.py",
                   f"{CoordParams().r_safe_m:g} m")
    text(s, MX, CONTENT_Y + 3.75, lw, 1.65,
         [[("Fix 1: ", {"bold": True}), (f"braking-distance barrier (Wang et al. 2017), ≥ {rs_m} from one "
                                         "constant-velocity neighbour by construction", {})],
          [("Fix 2: ", {"bold": True}), ("heartbeat grace after short radio gaps", {})]],
         size=SMALL_PT, bullets=True, space_after=8)
    # slide-quality replay figure made by docs/slides/make_replay_figure.py (checked against the logged robustness)
    rp = Path(__file__).resolve().parent / "figures/replay_separation_prefix.png"
    rj = rp.with_suffix(".json")
    rx = MX + lw + 0.35
    rw = SW - MX - rx
    if rp.exists() and rj.exists():
        rd = json.loads(rj.read_text())
        iw, ih = Image.open(rp).size
        h = rw * ih / iw
        s.shapes.add_picture(str(rp), Inches(rx), Inches(CONTENT_Y + 0.1), Inches(rw), Inches(h))
        NUM.add(n, "figure:prefix separation replay", rel(rp), rel(rp), "image")
        dmin_r = NUM.add(n, "replay min distance failed-to-working scout m", rd["min_distance_m"], rel(rj),
                         f"{rd['min_distance_m']:.2f} m")
        dt_r = rd["t_min_s"] - rd["t_fail_s"]
        after = NUM.add(n, "replay min time after failure s", round(dt_r, 1), rel(rj), f"{dt_r:.1f} s")
        cap = (f"Before the fix (replay, simulation): {rd['closest_working_scout_at_min']} came within {dmin_r} "
               f"of failed {rd['failed_scout']}, {after} after the failure")
        text(s, rx, CONTENT_Y + 0.15 + h, rw, 1.1, [cap], size=SMALL_PT, color=MUTED, margin=0.02)
    else:
        pending(s, rx, CONTENT_Y + 0.1, rw, 3.4, f"replay figure {rel(rp)} (make_replay_figure.py)", n)

    # 15 ------------------------------------------------------------- conclusion
    n = 15
    s = new_slide(prs, "Challenges and conclusion", "Hardest challenge, contributions, takeaway", n, notes.get(n, ""))
    ip = ROOT / "runs/integration/small_s0_high_a/score.json"
    sc = jload(ip)
    text(s, MX, CONTENT_Y + 0.05, 5.9, 0.5, ["Hardest challenge"], size=BODY_PT, bold=True, color=ACCENT, margin=0.02)
    if sc and "detector_frames" in sc:
        vr = sc["detector_frames"]["victim_view_recall"]
        model = sc.get("perception", {}).get("model", "")
        stock = "_dev" in model
        vrs = NUM.add(n, "victim-view recall, first integration run (stock COCO model)" if stock else
                      "victim-view recall, first integration run", vr, rel(ip), f"{vr * 100:.0f}%")
        chal = [f"Real-photo detector inside the simulator: a stock {'COCO ' if stock else ''}model "
                f"saw only {vrs} of victim views (first integration run, simulation)",
                "Response: train on HERIDAL; paste only held-out HERIDAL people"]
    else:
        chal = ["Real-photo detector inside the simulator",
                "Response: train on HERIDAL; paste only held-out HERIDAL people"]
        PENDING.append({"slide": n, "what": rel(ip)})
    text(s, MX, CONTENT_Y + 0.65, 5.9, 3.2, chal, size=SMALL_PT, bullets=True, space_after=12)
    cx2 = MX + 6.3
    text(s, cx2, CONTENT_Y + 0.05, SW - MX - cx2, 0.5, ["Contributions"], size=BODY_PT, bold=True, color=ACCENT,
         margin=0.02)
    text(s, cx2, CONTENT_Y + 0.65, SW - MX - cx2, 3.2,
         ["Open-source closed-loop SAR swarm simulator on real disaster imagery",
          "Detector + geotag covariance + fusion, scored on real photos and in simulation",
          "Failure recovery with STL rules monitored on every run and falsification-tested"],
         size=SMALL_PT, bullets=True, space_after=12)
    rect(s, MX, 5.55, SW - 2 * MX, 1.15, fill=INK, rounded=True)
    text(s, MX + 0.3, 5.55, SW - 2 * MX - 0.6, 1.15,
         [[("Takeaway: ", {"bold": True, "color": WHITE}),
           ("STL gave every run a measurable safety margin, and gave testing a precise target to attack",
            {"color": WHITE})]],
         size=BODY_PT, anchor=MSO_ANCHOR.MIDDLE, margin=0.02)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    side = out.with_name("numbers.json") if out.name == "deck.pptx" else out.with_suffix(".numbers.json")
    side.write_text(json.dumps({"deck": rel(out), "numbers": NUM.items, "pending": PENDING}, indent=1, default=str))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "deck.pptx"))
    ap.add_argument("--matrix", default=str(ROOT / "results/matrix.csv"))
    ap.add_argument("--falsification", default=str(ROOT / "results/falsification.csv"))
    ap.add_argument("--falsification-nodrift", default=str(ROOT / "results/falsification_nodrift.csv"))
    ap.add_argument("--falsification-prefix", default=str(ROOT / "results/falsification_prefix/falsification.csv"))
    ap.add_argument("--detector-csv", default=str(ROOT / "results/detector_test.csv"))
    ap.add_argument("--test-eval", default=str(ROOT / "runs/test_eval/metrics.json"))
    ap.add_argument("--val-eval", default=str(ROOT / "runs/val_eval/metrics.json"))
    ap.add_argument("--stills-dir", default=None, help="test hook: other folder with the demo stills")
    ap.add_argument("--figures-dir", default=None, help="test hook: other folder with result figures")
    args = ap.parse_args()
    if args.stills_dir:
        for k, v in STILLS.items():
            STILLS[k] = str(Path(args.stills_dir).resolve() / Path(v).name)
    if args.figures_dir:
        for k, pats in FIG_PATTERNS.items():
            FIG_PATTERNS[k] = [str(Path(args.figures_dir).resolve() / Path(pt).name) for pt in pats]
    out = build(args)
    print(f"wrote {rel(out)}: {len(Presentation(out).slides)} slides; {len(NUM.items)} sourced values; "
          f"{len(PENDING)} pending items")
    for p in PENDING:
        print(f"  PENDING slide {p['slide']}: {p['what']}")


if __name__ == "__main__":
    main()
