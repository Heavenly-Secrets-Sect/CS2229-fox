#!/usr/bin/env python3
"""Crop every figure out of the paper PDF (papers/yu26c.pdf) into papers/figures/ (git-ignored).

Needs PyMuPDF (`pip install pymupdf`, not a project dependency). The paper's figures are composites of
many embedded images and vector drawings, so extracting embedded images returns fragments. Instead each
page's drawings and images are clustered into regions, label text that sits inside a region is merged in,
and every region is matched to the "Figure N." caption directly below or beside it, then rendered at 300
dpi. A region the heuristic gets wrong is overridden in OVERRIDES (PDF points) after looking at contact.png.

    python3 scripts/extract_paper_figures.py      # papers/figures/fig_NN.png, papers/figures/contact.png
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pymupdf as fitz
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
PDF = REPO / "papers" / "yu26c.pdf"
OUT = REPO / "papers" / "figures"
DPI = 300
#: figure number -> (page index from 1, x0, y0, x1, y1) in PDF points, where the heuristic fails.
OVERRIDES: Dict[int, Tuple[int, float, float, float, float]] = {}
#: figures made of stacked panels or of images plus their own paragraphs: take everything between the top of
#: the first graphic and the caption, in the caption's columns.
UNION = {1, 15, 20, 21, 22}
#: captions that are short and centred but belong to a full-width figure.
FULL = {20, 21, 22}


def merge(rects: List[fitz.Rect], gap: float) -> List[fitz.Rect]:
    rects = [fitz.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        out: List[fitz.Rect] = []
        for r in rects:
            for i, o in enumerate(out):
                if (o + (-gap, -gap, gap, gap)).intersects(r):
                    out[i] = o | r
                    changed = True
                    break
            else:
                out.append(fitz.Rect(r))
        rects = out
    return rects


def page_regions(page: fitz.Page) -> List[fitz.Rect]:
    pr = page.rect
    rects: List[fitz.Rect] = []
    for info in page.get_image_info():
        r = fitz.Rect(info["bbox"])
        if r.width > 8 and r.height > 8:
            rects.append(r)
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if r.width >= pr.width * 0.97 and r.height >= pr.height * 0.97:
            continue                                      # page background
        if r.height < 1.6 or r.width < 1.6:
            continue                                      # hairlines: table rules, underlines
        rects.append(r)
    regions = merge(rects, 6.0)
    # label text that sits inside or against a region belongs to the figure
    blocks = [b for b in page.get_text("blocks") if b[6] == 0]
    for _ in range(3):
        for i, reg in enumerate(regions):
            for b in blocks:
                br = fitz.Rect(b[:4])
                nlines = b[4].count("\n")
                if re.match(r"\s*(Figure|Table)\s+\d+", b[4]):
                    continue
                if nlines > 6 or br.width > 0.62 * pr.width and nlines > 2:
                    continue                              # body paragraphs
                inter = (reg + (-3, -3, 3, 3)) & br
                if inter.is_valid and not inter.is_empty and inter.get_area() > 0.25 * br.get_area():
                    regions[i] = reg | br
        regions = merge(regions, 0.5)
    keep = [r for r in regions if r.width >= 70 and r.height >= 45 and r.y0 > 40 and r.y1 < pr.height - 30]
    return keep


def anchor_crop(page: fitz.Page, cap: fitz.Rect, num: int = 0) -> fitz.Rect:
    """The graphics cluster just above a caption, plus the label/sub-caption text that touches it.

    Body text above a figure is NOT used to find its top (text-heavy figures such as the qualitative
    ones contain paragraph-like blocks of their own); only drawings and images are, restricted to the
    caption's columns, and clusters are chosen by how close their bottom edge is to the caption.
    """
    pr = page.rect
    full = cap.width > 380 or num in FULL
    x0, x1 = (30.0, pr.width - 30.0) if full else (cap.x0 - 10, cap.x1 + 10)
    region = fitz.Rect(x0, 58.0, x1, cap.y0 + 1)
    rects: List[fitz.Rect] = []
    for info in page.get_image_info():
        r = fitz.Rect(info["bbox"])
        if r.width > 6 and r.height > 6:
            rects.append(r)
    for d in page.get_drawings():
        r = fitz.Rect(d["rect"])
        if r.get_area() > 0.35 * pr.get_area():
            continue                                      # page-size containers and clip frames
        if min(r.width, r.height) < 1.6 and max(r.width, r.height) > 120:
            continue                                      # long hairlines: the running-header rule, table rules
        if r.height < 1.6 and r.width < 1.6:
            continue
        rects.append(r)
    inside = [r for r in rects if r.y0 >= region.y0 - 2 and r.y1 <= region.y1 + 2
              and r.x0 >= region.x0 - 6 and r.x1 <= region.x1 + 6]
    clusters = merge(inside, 14.0)
    clusters = [c for c in clusters if c.width >= 40 and c.height >= 25]
    if not clusters:
        return region
    best = min(clusters, key=lambda c: abs(cap.y0 - c.y1) if c.y1 <= cap.y0 + 2 else 1e9)
    box = fitz.Rect(best)
    if num in UNION:
        for c in clusters:
            box |= c
        for b in page.get_text("blocks"):
            br = fitz.Rect(b[:4])
            if b[6] == 0 and br.y0 >= box.y0 - 2 and br.y1 <= cap.y0 + 1 and br.x0 >= region.x0 - 6 and br.x1 <= region.x1 + 6 \
                    and not re.match(r"\s*Figure\s+\d+\s*[.:]", b[4]):
                box |= br
        return box
    # panels side by side: clusters sharing the vertical band with the nearest one
    for c in clusters:
        if c is not best and min(c.y1, best.y1) - max(c.y0, best.y0) > 0.3 * min(c.height, best.height):
            box |= c
    # labels and sub-captions that touch the graphics
    for b in page.get_text("blocks"):
        if b[6] != 0:
            continue
        br = fitz.Rect(b[:4])
        if re.match(r"\s*Figure\s+\d+\s*[.:]", b[4]):
            continue
        nlines = b[4].count("\n") + (0 if b[4].endswith("\n") else 1)
        # short labels and sub-captions inside or just below the graphics; never text above them or paragraphs
        if nlines <= 3 and br.width <= box.width + 20 and br.y0 >= box.y0 - 2 and br.y1 <= cap.y0 + 1 \
                and (box + (-12, -4, 12, 40)).intersects(br):
            box |= br
    return box


def trim(pix: fitz.Pixmap, pad: int = 6) -> Image.Image:
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    import numpy as np
    a = np.asarray(im.convert("L"))
    ys, xs = np.where(a < 245)
    if len(xs) == 0:
        return im
    return im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad), min(im.height, ys.max() + pad)))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(PDF))
    captions: List[Tuple[int, int, fitz.Rect]] = []
    regions: List[Tuple[int, fitz.Rect]] = []
    for pno in range(len(doc)):
        page = doc[pno]
        for b in page.get_text("blocks"):
            m = re.match(r"\s*Figure\s+(\d+)\s*[.:]", b[4])
            if m:
                captions.append((pno, int(m.group(1)), fitz.Rect(b[:4])))
        for r in page_regions(page):
            regions.append((pno, r))
    chosen: Dict[int, Tuple[int, fitz.Rect]] = {}
    for pno, num, cap in captions:
        if num not in chosen:
            chosen[num] = (pno, anchor_crop(doc[pno], cap, num))
    for n, (p, x0, y0, x1, y1) in OVERRIDES.items():
        chosen[n] = (p - 1, fitz.Rect(x0, y0, x1, y1))
    for n, (pno, r) in sorted(chosen.items()):
        pix = doc[pno].get_pixmap(clip=r, dpi=DPI)
        trim(pix).save(OUT / f"fig_{n:02d}.png")
    cap_nums = sorted({n for _, n, _ in captions})
    print("captions:", cap_nums)
    print("cropped :", sorted(chosen))
    print("missing :", sorted(set(cap_nums) - set(chosen)))
    # contact sheet
    files = sorted(OUT.glob("fig_*.png"))
    thumbs = []
    for f in files:
        im = Image.open(f).convert("RGB")
        im.thumbnail((520, 340))
        t = Image.new("RGB", (540, 380), "white")
        t.paste(im, (10, 30))
        ImageDraw.Draw(t).text((10, 8), f.stem, fill="black")
        thumbs.append(t)
    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 540, rows * 380), "white")
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * 540, (i // cols) * 380))
    sheet.save(OUT / "contact.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
