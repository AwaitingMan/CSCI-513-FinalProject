"""Render a PNG preview of every slide in docs/slides/deck.pptx (no LibreOffice on this Mac).

    .venv/bin/python docs/slides/render_preview.py [deck.pptx] [--out docs/slides/preview]

It reads the .pptx itself (not a copy of the layout code) and draws every shape the deck builder uses:
text boxes (word wrap, bullets, alignment, anchoring, spacing), rectangles (solid, dashed, rounded), pictures,
tables and straight connectors with arrowheads. Text is measured with the same fonts (Arial, Courier New), so
wrapping is close to PowerPoint's but not identical.

It also checks the deck and prints a report (and preview/report.json):
  * text that does not fit its box (overflow),
  * any content text below 20 pt (the slide number at 14 pt is exempt),
  * text boxes that run off the slide.
Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
PPI = 144                       # 13.333 in x 7.5 in -> 1920 x 1080
EMU_IN = 914400
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
FONTS = {("Arial", False): "Arial.ttf", ("Arial", True): "Arial Bold.ttf",
         ("Courier New", False): "Courier New.ttf", ("Courier New", True): "Courier New Bold.ttf"}
LINE_FACTOR = 1.17              # PowerPoint single spacing for Arial is about 1.15-1.2 x font size
MIN_PT = 20
EXEMPT_PT = 14                  # slide number
_font_cache: dict = {}


def px(emu) -> float:
    return float(emu) / EMU_IN * PPI


def font(name: str, bold: bool, size_pt: float):
    key = (name if (name, bold) in FONTS else "Arial", bold, round(size_pt * 2))
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(FONT_DIR / FONTS[(key[0], bold)]), max(1, int(size_pt * PPI / 72)))
    return _font_cache[key]


def rgb(c, default=(0, 0, 0)):
    try:
        return tuple(int(str(c)[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def solid_fill(fill):
    try:
        if fill.type == 1:  # MSO_FILL.SOLID
            return rgb(fill.fore_color.rgb)
    except Exception:
        pass
    return None


def line_info(shape):
    ln = shape._element.spPr.find(qn("a:ln"))
    if ln is None or ln.find(qn("a:noFill")) is not None:
        return None
    col = ln.find(qn("a:solidFill"))
    c = (0, 0, 0)
    if col is not None and col.find(qn("a:srgbClr")) is not None:
        c = rgb(col.find(qn("a:srgbClr")).get("val"))
    w = int(ln.get("w", "12700")) / 12700 * PPI / 72
    dash = ln.find(qn("a:prstDash")) is not None
    head = ln.find(qn("a:tailEnd")) is not None
    return {"color": c, "width": max(1, round(w)), "dash": dash, "head": head}


def dashed_rect(d, box, color, width, r=0):
    x0, y0, x1, y1 = box
    dl, gl = 14, 9

    def dline(a, b):
        import math
        L = math.dist(a, b)
        n = int(L // (dl + gl)) + 1
        for i in range(n):
            s = i * (dl + gl) / L
            e = min(1, (i * (dl + gl) + dl) / L)
            if s >= 1:
                break
            d.line([(a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s),
                    (a[0] + (b[0] - a[0]) * e, a[1] + (b[1] - a[1]) * e)], fill=color, width=width)
    dline((x0 + r, y0), (x1 - r, y0))
    dline((x1, y0 + r), (x1, y1 - r))
    dline((x1 - r, y1), (x0 + r, y1))
    dline((x0, y1 - r), (x0, y0 + r))
    if r:
        for bb, a0 in (((x0, y0, x0 + 2 * r, y0 + 2 * r), 180), ((x1 - 2 * r, y0, x1, y0 + 2 * r), 270),
                       ((x1 - 2 * r, y1 - 2 * r, x1, y1), 0), ((x0, y1 - 2 * r, x0 + 2 * r, y1), 90)):
            d.arc(bb, a0, a0 + 90, fill=color, width=width)


# ------------------------------------------------------------------------------------------- text layout
def para_props(p):
    pPr = p._p.find(qn("a:pPr"))
    marL = indent = 0.0
    bullet = None
    if pPr is not None:
        marL = px(int(pPr.get("marL", "0")))
        indent = px(int(pPr.get("indent", "0")))
        bc = pPr.find(qn("a:buChar"))
        if bc is not None:
            clr = pPr.find(qn("a:buClr"))
            col = rgb(clr.find(qn("a:srgbClr")).get("val")) if clr is not None else None
            bullet = (bc.get("char"), col)
    sa = p.space_after.pt if p.space_after is not None else 0.0
    ls = p.line_spacing if isinstance(p.line_spacing, float) else 1.0
    return marL, indent, bullet, sa, ls


def run_style(r):
    f = r.font
    size = f.size.pt if f.size is not None else 18.0
    try:
        col = rgb(f.color.rgb)
    except Exception:
        col = (0, 0, 0)
    return {"size": size, "bold": bool(f.bold), "color": col, "name": f.name or "Arial"}


def layout_paragraph(p, width):
    """Returns (lines, height, styles); a line is a list of (x, text, style); x relative to text left."""
    marL, indent, bullet, sa, ls = para_props(p)
    words = []
    for r in p.runs:
        st = run_style(r)
        parts = r.text.split(" ")
        for i, w in enumerate(parts):
            words.append((w, st, i < len(parts) - 1))
    if not words:
        st = {"size": 18.0, "bold": False, "color": (0, 0, 0), "name": "Arial"}
        return [], st["size"] * LINE_FACTOR * PPI / 72 + sa * PPI / 72, [st], (marL, indent, bullet)
    lines, cur, x = [], [], 0.0
    avail = width - marL
    for w, st, trailing_space in words:
        f = font(st["name"], st["bold"], st["size"])
        ww = f.getlength(w)
        sp = f.getlength(" ") if trailing_space else 0.0
        if cur and x + ww > avail + 0.5:
            lines.append(cur)
            cur, x = [], 0.0
        cur.append((x, w, st))
        x += ww + sp
    if cur:
        lines.append(cur)
    h = 0.0
    for ln in lines:
        h += max(s["size"] for _, _, s in ln) * LINE_FACTOR * ls * PPI / 72
    h += sa * PPI / 72
    return lines, h, [st for _, st, _ in words], (marL, indent, bullet)


def line_width(line):
    x, w, st = line[-1]
    return x + font(st["name"], st["bold"], st["size"]).getlength(w)


def draw_text_frame(d, tf, box, issues, where, check=True):
    x0, y0, x1, y1 = box
    ml, mr, mt, mb = (px(tf.margin_left), px(tf.margin_right), px(tf.margin_top), px(tf.margin_bottom))
    tx0, tx1 = x0 + ml, x1 - mr
    width = tx1 - tx0
    blocks, total = [], 0.0
    for p in tf.paragraphs:
        lines, h, styles, geo = layout_paragraph(p, width)
        blocks.append((p, lines, h, geo))
        total += h
        for st in styles:
            if check and st["size"] < MIN_PT and abs(st["size"] - EXEMPT_PT) > 0.01 and p.text.strip():
                issues.append(f"{where}: font {st['size']:g} pt < {MIN_PT} pt: {p.text[:40]!r}")
        for ln in lines:
            if len(ln) == 1 and line_width(ln) > width - geo[0] + 1:
                issues.append(f"{where}: word wider than box: {ln[0][1]!r}")
    if blocks:   # last paragraph's space_after does not take room
        total -= (blocks[-1][0].space_after.pt if blocks[-1][0].space_after is not None else 0) * PPI / 72
    avail_h = (y1 - mb) - (y0 + mt)
    if check and total > avail_h + 2 and tf.text.strip():
        issues.append(f"{where}: text overflows box by {(total - avail_h) / PPI:.2f} in: {tf.text[:50]!r}")
    anchor = tf.vertical_anchor
    if anchor == MSO_ANCHOR.MIDDLE:
        y = y0 + mt + (avail_h - total) / 2
    elif anchor == MSO_ANCHOR.BOTTOM:
        y = y1 - mb - total
    else:
        y = y0 + mt
    for p, lines, h, (marL, indent, bullet) in blocks:
        ls = p.line_spacing if isinstance(p.line_spacing, float) else 1.0
        for li, ln in enumerate(lines):
            lh = max(s["size"] for _, _, s in ln) * LINE_FACTOR * ls * PPI / 72
            lw = line_width(ln)
            al = p.alignment
            if al == PP_ALIGN.CENTER:
                ox = tx0 + marL + (width - marL - lw) / 2
            elif al == PP_ALIGN.RIGHT:
                ox = tx1 - lw
            else:
                ox = tx0 + marL
            base_size = max(s["size"] for _, _, s in ln)
            asc = font("Arial", False, base_size).getmetrics()[0]
            baseline = y + (lh - base_size * PPI / 72) / 2 + asc
            if li == 0 and bullet:
                st0 = ln[0][2]
                bf = font("Arial", False, st0["size"])
                d.text((tx0 + marL + indent, baseline), bullet[0], font=bf, fill=bullet[1] or st0["color"],
                       anchor="ls")
            for x, w, st in ln:
                d.text((ox + x, baseline), w, font=font(st["name"], st["bold"], st["size"]), fill=st["color"],
                       anchor="ls")
            y += lh
        y += (p.space_after.pt if p.space_after is not None else 0) * PPI / 72


# ------------------------------------------------------------------------------------------- shapes
def render_slide(slide, W, H, issues, sn):
    img = Image.new("RGB", (W, H), solid_fill(slide.background.fill) or (255, 255, 255))
    d = ImageDraw.Draw(img)
    for k, sh in enumerate(slide.shapes):
        where = f"slide {sn} shape {k} ({sh.shape_type})"
        if sh._element.tag.endswith("cxnSp"):
            li = line_info(sh) or {"color": (0, 0, 0), "width": 2, "head": False}
            a = (px(sh.begin_x), px(sh.begin_y))
            b = (px(sh.end_x), px(sh.end_y))
            d.line([a, b], fill=li["color"], width=li["width"])
            if li["head"]:
                import math
                ang = math.atan2(b[1] - a[1], b[0] - a[0])
                L, Wd = 9 + 2.2 * li["width"], 5 + 1.4 * li["width"]
                p1 = (b[0] - L * math.cos(ang) + Wd * math.sin(ang), b[1] - L * math.sin(ang) - Wd * math.cos(ang))
                p2 = (b[0] - L * math.cos(ang) - Wd * math.sin(ang), b[1] - L * math.sin(ang) + Wd * math.cos(ang))
                d.polygon([b, p1, p2], fill=li["color"])
            continue
        x0, y0 = px(sh.left), px(sh.top)
        x1, y1 = x0 + px(sh.width), y0 + px(sh.height)
        box = (x0, y0, x1, y1)
        if x0 < -1 or y0 < -1 or x1 > W + 1 or y1 > H + 1:
            issues.append(f"{where}: off the slide {tuple(round(v) for v in box)}")
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            pic = Image.open(io.BytesIO(sh.image.blob)).convert("RGB")
            cl, cr, ct, cb = sh.crop_left, sh.crop_right, sh.crop_top, sh.crop_bottom
            if any((cl, cr, ct, cb)):
                W0, H0 = pic.size
                pic = pic.crop((round(W0 * cl), round(H0 * ct), round(W0 * (1 - cr)), round(H0 * (1 - cb))))
            img.paste(pic.resize((max(1, round(x1 - x0)), max(1, round(y1 - y0))), Image.LANCZOS),
                      (round(x0), round(y0)))
            continue
        if getattr(sh, "has_table", False) and sh.has_table:
            tbl = sh.table
            cy = y0
            for i, row in enumerate(tbl.rows):
                rh = px(row.height)
                cx = x0
                for j, col in enumerate(tbl.columns):
                    cw = px(col.width)
                    cell = tbl.cell(i, j)
                    f = solid_fill(cell.fill) or (255, 255, 255)
                    d.rectangle([cx, cy, cx + cw, cy + rh], fill=f, outline=(205, 210, 216), width=1)
                    draw_text_frame(d, cell.text_frame, (cx, cy, cx + cw, cy + rh), issues,
                                    f"{where} cell {i},{j}")
                    cx += cw
                cy += rh
            continue
        fill = solid_fill(sh.fill) if hasattr(sh, "fill") else None
        li = line_info(sh) if sh.shape_type in (MSO_SHAPE_TYPE.AUTO_SHAPE, MSO_SHAPE_TYPE.TEXT_BOX) else None
        rounded = sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE and "roundRect" in sh._element.xml
        r = 0
        if rounded:
            try:
                adj = sh.adjustments[0]
            except Exception:
                adj = 0.1667
            r = adj * min(x1 - x0, y1 - y0)
        if fill is not None or li is not None:
            if li and li["dash"]:
                if fill:
                    (d.rounded_rectangle if rounded else d.rectangle)(
                        box, **({"radius": r} if rounded else {}), fill=fill)
                dashed_rect(d, box, li["color"], li["width"], r=r)
            elif rounded:
                d.rounded_rectangle(box, radius=r, fill=fill, outline=li["color"] if li else None,
                                    width=li["width"] if li else 1)
            else:
                d.rectangle(box, fill=fill, outline=li["color"] if li else None, width=li["width"] if li else 1)
        if sh.has_text_frame and sh.text_frame.text.strip():
            draw_text_frame(d, sh.text_frame, box, issues, where)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deck", nargs="?", default=str(HERE / "deck.pptx"))
    ap.add_argument("--out", default=str(HERE / "preview"))
    a = ap.parse_args()
    prs = Presentation(a.deck)
    W, H = round(px(prs.slide_width)), round(px(prs.slide_height))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("slide_*.png"):
        old.unlink()
    issues: list[str] = []
    thumbs = []
    for i, s in enumerate(prs.slides, 1):
        im = render_slide(s, W, H, issues, i)
        p = out / f"slide_{i:02d}.png"
        im.save(p)
        thumbs.append(im)
        notes = s.notes_slide.notes_text_frame.text if s.has_notes_slide else ""
        if not notes.strip():
            issues.append(f"slide {i}: no speaker notes")
    # contact sheet
    cols, tw = 3, 640
    th = round(tw * H / W)
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * 16, rows * th + (rows + 1) * 16), (200, 204, 210))
    for k, im in enumerate(thumbs):
        sheet.paste(im.resize((tw, th), Image.LANCZOS), (16 + (k % cols) * (tw + 16), 16 + (k // cols) * (th + 16)))
    sheet.save(out / "contact_sheet.png")
    (out / "report.json").write_text(json.dumps({"deck": a.deck, "slides": len(thumbs), "issues": issues}, indent=1))
    print(f"rendered {len(thumbs)} slides -> {out}/slide_XX.png, contact_sheet.png")
    print("issues:" if issues else "issues: none")
    for x in issues:
        print("  " + x)
    sys.exit(1 if issues else 0)


if __name__ == "__main__":
    main()
