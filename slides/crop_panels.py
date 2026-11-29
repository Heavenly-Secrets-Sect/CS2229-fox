#!/usr/bin/env python3
"""Split the multi-panel paper figures into one picture per panel (papers/figures/panels/, git-ignored).

The fractions are (x0, y0, x1, y1) of the cropped figure PNG made by scripts/extract_paper_figures.py,
read off the figures by eye; check papers/figures/panels/contact.png after changing one.
"""
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "papers" / "figures"
OUT = FIG / "panels"
PANELS = {
    "fig_01a": ("fig_01", (0.0, 0.0, 1.0, 0.395)),
    "fig_01b": ("fig_01", (0.0, 0.395, 1.0, 0.735)),
    "fig_01c": ("fig_01", (0.0, 0.735, 1.0, 1.0)),
    "fig_02a": ("fig_02", (0.0, 0.26, 0.50, 1.0)),
    "fig_02b": ("fig_02", (0.545, 0.26, 1.0, 1.0)),
    "fig_03a": ("fig_03", (0.0, 0.0, 0.53, 1.0)),
    "fig_03b": ("fig_03", (0.55, 0.0, 1.0, 1.0)),
    "fig_15a": ("fig_15", (0.0, 0.0, 1.0, 0.245)),
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (src, (x0, y0, x1, y1)) in PANELS.items():
        im = Image.open(FIG / f"{src}.png")
        w, h = im.size
        im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))).save(OUT / f"{name}.png")
    files = sorted(OUT.glob("fig_*.png"))
    sheet = Image.new("RGB", (4 * 520, 2 * 400), "white")
    for i, f in enumerate(files):
        t = Image.open(f).convert("RGB")
        t.thumbnail((500, 380))
        sheet.paste(t, ((i % 4) * 520 + 10, (i // 4) * 400 + 10))
    sheet.save(OUT / "contact.png")
    print("wrote", len(files), "panels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
