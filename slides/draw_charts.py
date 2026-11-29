#!/usr/bin/env python3
"""Redraw, with matplotlib and seaborn, the paper figures whose crops are too small or too low-resolution to read on a slide.

Serif (Times-like, STIX) text as in the paper. Values are read off the paper's own labels and are noted per chart.
Output: papers/figures/panels/ (git-ignored).

    python3 slides/draw_charts.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "papers" / "figures" / "panels"
NAVY, BLUE, ORANGE = "#14224A", "#2552B0", "#E08A2C"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "axes.edgecolor": NAVY, "text.color": NAVY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY, "font.size": 15})


def fig15() -> Path:
    """Paper Figure 15(a), Layer 2 Head 23: reliance (%) of one risky head before and after the intervention.

    Values printed in the paper's panel: system reliance 84.05% -> 7.39%, text reliance 4.73% -> 40.45%,
    visual-attention entropy H = 4.36 -> 2.76.
    """
    d = pd.DataFrame({"Trạng thái": ["Baseline", "Baseline", "Can thiệp", "Can thiệp"],
                      "Nguồn": ["System prompt", "Văn bản", "System prompt", "Văn bản"],
                      "Độ tin cậy (%)": [84.05, 4.73, 7.39, 40.45]})
    sns.set_theme(style="whitegrid", font="serif", rc=dict(plt.rcParams))
    plt.rcParams["font.serif"] = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=250)
    sns.barplot(d, x="Trạng thái", y="Độ tin cậy (%)", hue="Nguồn", palette=[BLUE, ORANGE], ax=ax)
    for c in ax.containers:
        ax.bar_label(c, labels=[f"{v.get_height():.2f}%".replace(".", ",") for v in c], padding=3, color=NAVY)
    ax.set_ylim(0, 100)
    ax.set_xlabel("")
    ax.set_title("Layer 2, Head 23: entropy chú ý thị giác H = 4,36 → 2,76", fontsize=14)
    ax.legend(frameon=False, loc="upper right")
    sns.despine()
    fig.tight_layout()
    path = OUT / "fig_15_redraw.png"
    fig.savefig(path)
    return path


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("wrote", fig15().relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
