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
    """Paper Figure 15(a), Layer 2 Head 23, one risky head before and after the intervention.

    Printed in the paper's panel: system reliance 84.05% -> 7.39%, text reliance 4.73% -> 40.45%,
    visual-attention entropy H = 4.36 -> 2.76. The paper uses text reliance only to illustrate the redistribution.
    """
    d = pd.DataFrame({"Trạng thái": ["Baseline", "Baseline", "Can thiệp", "Can thiệp"],
                      "Nguồn": ["System prompt", "Văn bản (câu hỏi, ngữ cảnh)", "System prompt", "Văn bản (câu hỏi, ngữ cảnh)"],
                      "Khối lượng chú ý (%)": [84.05, 4.73, 7.39, 40.45]})
    sns.set_theme(style="whitegrid", font="serif", rc=dict(plt.rcParams))
    plt.rcParams["font.serif"] = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.9), dpi=250, gridspec_kw={"width_ratios": [1.7, 1]})
    sns.barplot(d, x="Trạng thái", y="Khối lượng chú ý (%)", hue="Nguồn", palette=[BLUE, ORANGE], ax=ax)
    for c in ax.containers:
        ax.bar_label(c, labels=[f"{v.get_height():.2f}%".replace(".", ",") for v in c], padding=3, color=NAVY, fontsize=12)
    ax.set_ylim(0, 105)
    ax.set_xlabel("")
    ax.set_title("Chú ý rơi vào đâu", fontsize=15)
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    ent = pd.DataFrame({"Trạng thái": ["Baseline", "Can thiệp"], "Entropy": [4.36, 2.76]})
    sns.barplot(ent, x="Trạng thái", y="Entropy", color="#3A8F5B", ax=ax2)
    for c in ax2.containers:
        ax2.bar_label(c, labels=[f"{v.get_height():.2f}".replace(".", ",") for v in c], padding=3, color=NAVY, fontsize=12)
    ax2.set_ylim(0, 5.2)
    ax2.set_xlabel("")
    ax2.set_ylabel("")
    ax2.set_title("Entropy chú ý lên ảnh", fontsize=15)
    sns.despine()
    fig.tight_layout()
    path = OUT / "fig_15_redraw.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig15_plain() -> Path:
    """Figure 15(a) again, for the short deck: black text and a colour-blind-safe palette (Okabe-Ito).

    Same three numbers the paper prints on its panel (Layer 2, Head 23): system reliance 84.05% -> 7.39%,
    text reliance 4.73% -> 40.45%, visual-attention entropy 4.36 -> 2.76. Nothing is read off the heatmaps.
    """
    blue, orange, green, ink = "#0072B2", "#E69F00", "#009E73", "#000000"
    rc = {"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": ink,
          "font.size": 16}
    with plt.rc_context(rc):
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.1), dpi=250, gridspec_kw={"width_ratios": [1.8, 1]})
        x = [0, 1]
        w = 0.36
        sysb = ax.bar([v - w / 2 for v in x], [84.05, 7.39], w, color=blue, label="System prompt (phần trước ảnh)")
        txtb = ax.bar([v + w / 2 for v in x], [4.73, 40.45], w, color=orange, label="Văn bản (câu hỏi + phần đã sinh)")
        for bars in (sysb, txtb):
            ax.bar_label(bars, labels=[f"{b.get_height():.2f}%".replace(".", ",") for b in bars], padding=3, fontsize=15)
        ax.set_xticks(x, ["Trước can thiệp", "Sau can thiệp"])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Phần attention (%)")
        ax.set_title("Tỉ lệ attention vào system prompt và văn bản", fontsize=17)
        ax.legend(frameon=False, loc="upper right", fontsize=14)
        eb = ax2.bar(x, [4.36, 2.76], 0.55, color=green)
        ax2.bar_label(eb, labels=["4,36", "2,76"], padding=3, fontsize=15)
        ax2.set_xticks(x, ["Trước can thiệp", "Sau can thiệp"])
        ax2.set_ylabel("thấp = tập trung hơn")
        ax2.set_ylim(0, 5.2)
        ax2.set_title("Entropy attention trên ảnh", fontsize=17)
        for a in (ax, ax2):
            a.spines[["top", "right"]].set_visible(False)
            a.grid(False)
        fig.tight_layout()
        path = OUT / "fig_15_plain.png"
        fig.savefig(path, facecolor="white")
        plt.close(fig)
    return path


def _save(fig, name: str) -> Path:
    fig.tight_layout()
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    return path


def _theme():
    sns.set_theme(style="whitegrid", font="serif", rc=dict(plt.rcParams))
    plt.rcParams["font.serif"] = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]


def tokens() -> Path:
    """The input X as a strip of tokens: system prompt, image tokens, text tokens, then the generated token."""
    from matplotlib.patches import FancyBboxPatch
    _theme()
    fig, ax = plt.subplots(figsize=(8.19, 2.26), dpi=250)
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    seq = [("sys", "sys")] * 3 + [("vis", "v")] * 8 + [("txt", "txt")] * 4
    x = 0.2
    spans = {}
    for i, (g, lab) in enumerate(seq):
        ax.add_patch(FancyBboxPatch((x, 1.0), 0.95, 1.0, boxstyle="round,pad=0.02", fc=GROUP[g], ec=NAVY, lw=1.2, alpha=0.9))
        ax.text(x + 0.475, 1.5, lab if g != "vis" else ("…" if i == 8 else "v"), ha="center", va="center", color="white", fontsize=13)
        spans.setdefault(g, [x, x])[1] = x + 0.95
        x += 1.1
    ax.add_patch(FancyBboxPatch((x + 0.6, 1.0), 1.5, 1.0, boxstyle="round,pad=0.02", fc="white", ec=NAVY, lw=1.6, ls="--"))
    ax.text(x + 1.35, 1.5, "$y_t$", ha="center", va="center", fontsize=17)
    ax.annotate("", xy=(x + 0.55, 1.5), xytext=(x - 0.1, 1.5), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.8))
    for g, name in (("sys", "$\\mathbf{X}_{sys}$ (system prompt)"), ("vis", "$\\mathbf{X}_{vis}$ (token ảnh)"), ("txt", "$\\mathbf{X}_{txt}$ (câu hỏi)")):
        x0, x1 = spans[g]
        ax.plot([x0, x1], [0.8, 0.8], color=GROUP[g], lw=3)
        ax.text((x0 + x1) / 2, 0.35, name, ha="center", va="center", fontsize=14, color=NAVY)
    ax.text(x + 1.35, 2.5, "token được sinh", ha="center", fontsize=13, color=NAVY)
    return _save(fig, "theory_tokens.png")


def softmax_bars() -> Path:
    """Logits of three candidate words and the probabilities softmax turns them into."""
    import numpy as np
    _theme()
    words = ["car", "bus", "truck"]
    z = np.array([2.0, 1.0, 0.1])
    p = np.exp(z) / np.exp(z).sum()
    fig, axes = plt.subplots(1, 2, figsize=(8.19, 3.04), dpi=250)
    for ax, vals, title, col, fmt in ((axes[0], z, "Logit (điểm thô)", BLUE, "{:.1f}"), (axes[1], p, "Xác suất sau softmax", ORANGE, "{:.2f}")):
        sns.barplot(x=words, y=vals, color=col, ax=ax)
        for c in ax.containers:
            ax.bar_label(c, labels=[fmt.format(v).replace(".", ",") for v in vals], padding=3)
        ax.set_title(title, fontsize=16)
        ax.set_ylim(0, max(vals) * 1.25)
    axes[1].set_ylim(0, 1)
    sns.despine()
    return _save(fig, "theory_softmax.png")


def attention_row() -> Path:
    """One row of an attention matrix over six tokens, coloured by group."""
    _theme()
    labels = ["sys", "txt", "v1", "v2", "v3", "v4"]
    groups = ["sys", "txt", "vis", "vis", "vis", "vis"]
    vals = [0.50, 0.10, 0.20, 0.10, 0.05, 0.05]
    fig, ax = plt.subplots(figsize=(6.40, 3.28), dpi=250)
    bars = ax.bar(labels, vals, color=[GROUP[g] for g in groups], edgecolor=NAVY)
    ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in vals], padding=3)
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("trọng số chú ý A")
    ax.set_title("Một hàng attention: token hiện tại nhìn vào đâu (tổng = 1)", fontsize=15)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GROUP["sys"], label="system prompt"), Patch(color=GROUP["txt"], label="văn bản"), Patch(color=GROUP["vis"], label="ảnh")], frameon=False)
    sns.despine()
    return _save(fig, "theory_attention_row.png")


def entropy_panels() -> Path:
    """Entropy of a focused versus a spread-out attention over four image tokens."""
    import numpy as np
    _theme()
    cases = (("Tập trung", [0.7, 0.1, 0.1, 0.1]), ("Dàn đều", [0.25, 0.25, 0.25, 0.25]))
    fig, axes = plt.subplots(1, 2, figsize=(6.71, 2.81), dpi=250, sharey=True)
    for ax, (name, p) in zip(axes, cases):
        p = np.array(p)
        h = -(p * np.log(p)).sum()
        bars = ax.bar(["v1", "v2", "v3", "v4"], p, color=BLUE, edgecolor=NAVY)
        ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in p], padding=2)
        ax.set_title(f"{name}: Entropy = {h:.2f}".replace(".", ","), fontsize=15)
        ax.set_ylim(0, 0.85)
    axes[0].set_ylabel("chú ý đã chuẩn hoá")
    sns.despine()
    return _save(fig, "theory_entropy.png")


def causal_graphs() -> Path:
    """See versus do: X -> M -> Y, and the same graph after do(M) removes the arrow into M."""
    from matplotlib.patches import Circle
    _theme()
    fig, axes = plt.subplots(1, 2, figsize=(8.19, 2.81), dpi=250)
    for ax, title, intervene in ((axes[0], "Quan sát", False), (axes[1], "Can thiệp do(M)", True)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.axis("off")
        ax.set_title(title, fontsize=17)
        pos = {"X": (1.4, 1.8), "M": (5, 1.8), "Y": (8.6, 1.8)}
        for k, (x, y) in pos.items():
            ax.add_patch(Circle((x, y), 0.8, fc=("#FDE7C8" if (k == "M" and intervene) else "#E4EBF8"), ec=NAVY, lw=1.6))
            ax.text(x, y, k, ha="center", va="center", fontsize=20)
        ax.annotate("", xy=(4.1, 1.8), xytext=(2.3, 1.8), arrowprops=dict(arrowstyle="->", lw=2, color=NAVY))
        ax.annotate("", xy=(7.7, 1.8), xytext=(5.9, 1.8), arrowprops=dict(arrowstyle="->", lw=2, color=NAVY))
        if intervene:
            ax.plot([3.0, 3.4], [2.15, 1.45], color="#B3261E", lw=3)
            ax.plot([3.4, 3.0], [2.15, 1.45], color="#B3261E", lw=3)
            ax.text(5, 0.45, "M bị ép về một giá trị cố định", ha="center", fontsize=14, color="#B3261E")
        else:
            ax.text(5, 0.45, "ảnh hưởng của X đi qua M", ha="center", fontsize=14)
    return _save(fig, "theory_causal.png")


def hallucination_sets() -> Path:
    """Object hallucination as sets: what is in the image versus what the model mentions (illustrative example)."""
    from matplotlib.patches import FancyBboxPatch
    _theme()
    RED = "#B3261E"
    fig, ax = plt.subplots(figsize=(8.19, 3.59), dpi=250)
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.4, 1.2), 7.6, 6.3, boxstyle="round,pad=0.1", fc="#E4EBF8", ec=NAVY, lw=1.8))
    ax.text(4.2, 6.9, "Trong ảnh (sự thật)", ha="center", fontsize=17, fontweight="bold")
    for i, t in enumerate(["person", "surfboard"]):
        ax.add_patch(FancyBboxPatch((1.6, 4.9 - i * 1.5), 5.2, 1.0, boxstyle="round,pad=0.05", fc="white", ec=BLUE, lw=1.6))
        ax.text(4.2, 5.4 - i * 1.5, t, ha="center", va="center", fontsize=16)
    ax.annotate("", xy=(12.4, 4.3), xytext=(8.4, 4.3), arrowprops=dict(arrowstyle="->", lw=2.4, color=NAVY))
    ax.text(10.4, 4.85, "LVLM mô tả", ha="center", fontsize=14)
    ax.add_patch(FancyBboxPatch((12.6, 1.2), 8.0, 6.3, boxstyle="round,pad=0.1", fc="#FDF1E3", ec=NAVY, lw=1.8))
    ax.text(16.6, 6.9, "Mô hình nêu ra", ha="center", fontsize=17, fontweight="bold")
    for i, (t, bad) in enumerate([("person", False), ("surfboard", False), ("boat", True)]):
        ax.add_patch(FancyBboxPatch((13.8, 5.0 - i * 1.4), 5.6, 0.95, boxstyle="round,pad=0.05", fc=("#F9D6D2" if bad else "white"), ec=(RED if bad else BLUE), lw=(2.4 if bad else 1.6)))
        ax.text(16.6, 5.47 - i * 1.4, t + ("   không có trong ảnh" if bad else ""), ha="center", va="center", fontsize=(14 if bad else 16), color=(RED if bad else NAVY))
    ax.text(10.5, 0.35, "Ảo giác đối tượng: nêu ra vật thể không thuộc tập vật thể trong ảnh (ví dụ minh hoạ)", ha="center", fontsize=14, color=NAVY)
    return _save(fig, "theory_hallucination.png")


def assumption_flow() -> Path:
    """The attention-intensity assumption and the two fixes it motivates."""
    from matplotlib.patches import FancyBboxPatch
    _theme()
    fig, ax = plt.subplots(figsize=(8.19, 2.89), dpi=250)
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec=NAVY, fs=15):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec=ec, lw=1.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    box(0.3, 2.7, 5.6, 2.0, "Giả định:\nchú ý ảnh quá ít\n→ ảo giác", "#FDF1E3")
    box(8.4, 4.9, 5.6, 1.9, "Tăng chú ý thị giác\n(PAI)", "#E4EBF8")
    box(8.4, 0.6, 5.6, 1.9, "Triệt prior ngôn ngữ\n(VCD, ICD)", "#E4EBF8")
    box(16.0, 2.7, 4.8, 2.0, "Paper hỏi:\ngiả định có\nđúng không?", "#F9D6D2", ec="#B3261E")
    for (x0, y0, x1, y1) in ((5.9, 3.9, 8.3, 5.6), (5.9, 3.5, 8.3, 1.8), (14.1, 5.6, 16.0, 4.2), (14.1, 1.8, 16.0, 3.2)):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=2.2, color=NAVY))
    return _save(fig, "theory_assumption.png")


def fp16_spacing() -> Path:
    """Spacing between neighbouring fp16 numbers grows with magnitude; at 10^4 it is 8."""
    import numpy as np
    _theme()
    x = np.logspace(0, 4.7, 400)
    step = 2.0 ** (np.floor(np.log2(x)) - 10)
    fig, ax = plt.subplots(figsize=(6.40, 3.43), dpi=250)
    ax.plot(x, step, color=BLUE, lw=2.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.scatter([1e4], [8], color="#B3261E", zorder=5, s=70)
    ax.annotate(r"ở mức $10^4$: bước = 8", xy=(1e4, 8), xytext=(30, 0.4), fontsize=15, arrowprops=dict(arrowstyle="->", color="#B3261E"), color="#B3261E")
    ax.set_xlabel("độ lớn của số (fp16)")
    ax.set_ylabel("khoảng cách tới số liền kề")
    ax.set_title("Số càng lớn, fp16 càng thô", fontsize=16)
    sns.despine()
    return _save(fig, "theory_fp16.png")


def causal_fox() -> Path:
    """Fox's causal graph: observation (all heads run normally) versus do(H_R) (risky heads forced to background noise)."""
    from matplotlib.patches import Circle
    _theme()
    RED = "#B3261E"
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), dpi=250)
    pos = {"sys": (1.3, 3.2), "vis": (1.3, 0.9), "HR": (5.0, 3.2), "HS": (5.0, 0.9), "Y": (8.7, 2.05)}
    lab = {"sys": "$X_{sys}$", "vis": "$X_{vis}$", "HR": "$H_R$", "HS": "$H_S$", "Y": "$Y_t$"}
    col = {"sys": "#FDE7C8", "vis": "#E4EBF8", "HR": "#F9D6D2", "HS": "#E4EBF8", "Y": "#E8F3EC"}
    for ax, title, do in ((axes[0], "Quan sát: $P_{obs}$", False), (axes[1], "Can thiệp: $P_{do}$", True)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=19)
        for k, (x, y) in pos.items():
            fc = "#FFE9A8" if (do and k == "HR") else col[k]
            ax.add_patch(Circle((x, y), 0.78, fc=fc, ec=(RED if k == "HR" else NAVY), lw=2.0 if k == "HR" else 1.6))
            ax.text(x, y, lab[k], ha="center", va="center", fontsize=17)
        def arrow(a, b, color=NAVY, lw=2.0):
            (x0, y0), (x1, y1) = pos[a], pos[b]
            dx, dy = x1 - x0, y1 - y0
            n = (dx * dx + dy * dy) ** 0.5
            ax.annotate("", xy=(x1 - 0.85 * dx / n, y1 - 0.85 * dy / n), xytext=(x0 + 0.85 * dx / n, y0 + 0.85 * dy / n),
                        arrowprops=dict(arrowstyle="->", lw=lw, color=color))
        arrow("vis", "HS")
        arrow("HS", "Y")
        arrow("HR", "Y", color=RED)
        arrow("sys", "HR", color=RED)
        if do:
            ax.plot([2.95, 3.35], [3.45, 2.95], color=RED, lw=4)
            ax.plot([3.35, 2.95], [3.45, 2.95], color=RED, lw=4)
            ax.text(5.0, 4.25, "ép về nhiễu nền", ha="center", fontsize=14, color=RED)
        else:
            ax.text(5.0, 4.25, "đường tắt đang chạy", ha="center", fontsize=14, color=RED)
    return _save(fig, "theory_causal_fox.png")


def jsd_examples() -> Path:
    """JSD between two next-token distributions: strong disagreement versus near agreement (natural logarithm)."""
    import numpy as np
    _theme()

    def jsd(p, q):
        p, q = np.array(p), np.array(q)
        m = (p + q) / 2
        kl = lambda a, b: float((a * np.log(a / b)).sum())
        return 0.5 * kl(p, m) + 0.5 * kl(q, m)

    cases = (("Bất đồng", [0.9, 0.1], [0.1, 0.9]), ("Đồng thuận", [0.6, 0.4], [0.5, 0.5]))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), dpi=250, sharey=True)
    xs = np.arange(2)
    for ax, (name, p_, q_) in zip(axes, cases):
        b1 = ax.bar(xs - 0.2, p_, 0.4, color=BLUE, edgecolor=NAVY, label="$P_{obs}$")
        b2 = ax.bar(xs + 0.2, q_, 0.4, color=ORANGE, edgecolor=NAVY, label="$P_{do}$")
        for b in (b1, b2):
            ax.bar_label(b, labels=[f"{v.get_height():.2f}".replace(".", ",") for v in b], padding=2, fontsize=13)
        ax.set_xticks(xs, ["car", "bus"])
        ax.set_ylim(0, 1.1)
        ax.set_title(f"{name}: JSD = {jsd(p_, q_):.2f}".replace(".", ","), fontsize=17)
    axes[0].set_ylabel("xác suất token")
    axes[0].legend(frameon=False, loc="upper center", fontsize=14)
    sns.despine()
    return _save(fig, "theory_jsd.png")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (jsd_examples, causal_fox, fig15, fig15_plain, tokens, softmax_bars, attention_row, entropy_panels, causal_graphs, hallucination_sets, assumption_flow, fp16_spacing):
        print("wrote", fn().relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
