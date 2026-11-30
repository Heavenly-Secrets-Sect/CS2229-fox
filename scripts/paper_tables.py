#!/usr/bin/env python3
"""Paper tables beside what we measured: the paper's own layout, one extra "ours" value per cell.

Paper values are transcribed from the PMLR v306 PDF (yu26c.pdf), Tables 1, 2, 6-15.
"Ours" is computed from the evaluated run files (`evaluate` output), never typed in:
the mean over the seeds that exist, with the seed count kept so a reader can see
a one-seed cell from a ten-seed cell. A cell we did not run is None.

    python3 scripts/paper_tables.py --json out.json          # every number with its seed count
    python3 scripts/paper_tables.py --slides DIR              # slide HTML files into DIR/project/slides
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from foxrepro.bench import report as R  # noqa: E402

REPORTS = Path(os.path.expanduser("~/.cache/fox-repro/reports"))
LLAVA, IBLIP, SHIKRA = "llava", "instructblip", "shikra"
SPLITS = ("random", "popular", "adversarial")
METHODS = ("sampling", "vcd", "icd", "opera", "causalmm", "sid", "fox")
LABEL = {"sampling": "Sampling", "vcd": "VCD", "icd": "ICD", "opera": "OPERA",
         "causalmm": "CausalMM", "sid": "SID", "fox": "Ours"}

# --------------------------------------------------------------------------- #
# the paper, as printed
# --------------------------------------------------------------------------- #
T1 = {  # accuracy: backbone -> method -> (ran, pop, adv)
    LLAVA: {"sampling": (85.13, 82.53, 76.77), "vcd": (86.84, 80.87, 75.33), "icd": (86.27, 83.57, 77.90),
            "opera": (89.27, 86.80, 81.13), "causalmm": (89.15, 86.63, 81.27), "sid": (88.67, 85.37, 81.10),
            "fox": (89.33, 86.70, 81.93)},
    IBLIP: {"sampling": (86.33, 80.53, 77.33), "vcd": (85.97, 80.63, 78.77), "icd": (87.93, 80.47, 77.70),
            "opera": (89.73, 83.07, 81.57), "causalmm": (87.97, 83.25, 81.32), "sid": (87.43, 83.53, 78.60),
            "fox": (89.80, 83.40, 80.60)},
    SHIKRA: {"sampling": (81.63, 80.20, 75.57), "vcd": (78.13, 80.60, 73.80), "icd": (79.07, 79.13, 75.87),
             "opera": (83.73, 83.27, 79.37), "causalmm": (82.77, 82.93, 78.53), "sid": (82.27, 79.20, 79.13),
             "fox": (84.97, 82.27, 78.77)},
}
T8 = {  # F1
    LLAVA: {"sampling": (85.59, 83.40, 79.06), "vcd": (86.83, 82.05, 78.00), "icd": (86.46, 84.18, 79.83),
            "opera": (88.72, 86.59, 81.87), "causalmm": (88.63, 86.17, 81.93), "sid": (88.18, 85.21, 81.69),
            "fox": (88.74, 86.30, 82.26)},
    IBLIP: {"sampling": (86.14, 81.55, 78.80), "vcd": (85.70, 81.12, 79.87), "icd": (87.90, 81.74, 79.82),
            "opera": (89.43, 83.19, 82.34), "causalmm": (87.83, 83.27, 82.23), "sid": (86.10, 83.51, 80.34),
            "fox": (89.44, 83.77, 81.56)},
    SHIKRA: {"sampling": (82.17, 81.06, 77.44), "vcd": (79.13, 81.12, 75.90), "icd": (80.14, 80.20, 77.89),
             "opera": (83.66, 83.21, 80.01), "causalmm": (82.53, 82.89, 79.47), "sid": (82.28, 79.97, 80.20),
             "fox": (84.68, 82.27, 79.55)},
}
T2 = {  # CHAIR: backbone -> method -> (CS, CI)
    LLAVA: {"sampling": (57.60, 17.18), "vcd": (54.00, 16.02), "icd": (53.40, 15.67), "opera": (49.00, 13.52),
            "causalmm": (47.60, 13.49), "sid": (53.40, 15.40), "fox": (46.40, 12.90)},
    IBLIP: {"sampling": (56.00, 16.91), "vcd": (56.20, 16.65), "icd": (55.40, 16.52), "opera": (45.00, 13.15),
            "causalmm": (43.20, 13.05), "sid": (54.00, 16.89), "fox": (42.40, 11.98)},
    SHIKRA: {"sampling": (56.40, 15.96), "vcd": (59.00, 15.58), "icd": (57.60, 14.68), "opera": (53.60, 14.20),
             "causalmm": (53.00, 14.27), "sid": (54.20, 14.79), "fox": (52.00, 13.66)},
}
T9 = {  # LLaVA greedy: method -> (ran acc, ran f1, pop acc, pop f1, adv acc, adv f1, CS, CI)
    "sampling": (89.33, 89.28, 85.93, 86.33, 79.10, 80.95, 50.90, 15.40),
    "vcd": (87.97, 87.84, 85.33, 85.67, 78.43, 80.26, 54.60, 16.60),
    "opera": (89.27, 88.72, 86.80, 86.59, 81.13, 81.87, 49.00, 13.52),
    "sid": (89.33, 89.10, 86.47, 86.25, 81.77, 82.31, 48.00, 13.60),
    "fox": (89.43, 88.81, 87.07, 86.60, 82.43, 82.64, 42.60, 12.16),
}
T10 = {  # backbone -> method -> (acc, f1, CS, CI)
    "Qwen3-VL-8B": {"sampling": (86.43, 85.90, 52.80, 12.98), "vcd": (86.87, 86.23, 50.96, 12.41),
                    "sid": (86.93, 86.30, 51.34, 12.56), "fox": (87.03, 86.57, 48.12, 11.84)},
    "InternVL3-8B": {"sampling": (87.68, 87.11, 50.84, 12.21), "vcd": (88.09, 87.46, 48.97, 11.66),
                     "sid": (88.15, 87.54, 49.28, 11.79), "fox": (88.42, 87.88, 45.63, 11.02)},
}
T11_MMB = {"sampling": (63.1, 62.4, 63.8), "vcd": (62.7, 61.8, 63.5), "fox": (63.8, 62.7, 64.6)}
T11_MV = {"LLaVA-1.5 Sampling": 19.53, "LLaVA-1.5 + Fox": 20.16, "Qwen3-VL Sampling": 72.54, "Qwen3-VL + Fox": 72.81}
T12 = {"random": (83.45, 83.71, 53.42, 15.94), "mean_all": (84.08, 84.19, 52.06, 15.21),
       "x_last": (85.02, 84.88, 48.63, 13.88), "y_prev": (84.91, 84.76, 49.12, 14.07),
       "both": (85.99, 85.77, 46.40, 12.90)}
T14 = {"fixed": (49.20, 13.74, 74.91), "dynamic": (47.68, 13.21, 75.83), "hybrid": (46.40, 12.90, 76.57)}
T7 = {0: (81.75, 82.90), 1: (85.33, 85.35), 2: (85.97, 85.77), 3: (85.98, 85.53)}
T6 = {"sampling": (110, 437, 76.77), "vcd": (204, 893, 75.33), "opera": (None, 2560, 81.13),
      "sid": (202, 890, 81.10), "fox": (206, 1040, 81.93)}
T15 = {"LLaVA-1.5": ("L2-13", 81.93, "L3-15", 81.27), "InstructBLIP": ("L4-10", 80.60, "L4-10", 80.03),
       "Shikra": ("L3-10", 78.77, "L3-11", 77.93), "Qwen3-VL-8B": ("L3-10", 87.03, "L3-10", 86.82),
       "InternVL3-8B": ("L3-11", 88.42, "L3-12", 88.03)}
T13 = {"Visual tokens, m_vis": 0.57, "Text tokens, m_txt": 0.62, "System tokens, m_sys": 0.82, "Tail ROC-AUC": 1.00}

# --------------------------------------------------------------------------- #
# ours, from the run files
# --------------------------------------------------------------------------- #
_RES: Optional[List["R.RunResult"]] = None


def results() -> List["R.RunResult"]:
    global _RES
    if _RES is None:
        _RES = R.load_results(REPORTS)
    return _RES


def _metric(r: "R.RunResult", key: str) -> Optional[float]:
    m = r.met
    if r.benchmark == "pope":
        if key == "acc":
            return 100.0 * float(m["accuracy"]["point"])
        if key == "f1":
            return 100.0 * float(m["f1"]["point"])
    if r.benchmark == "chair":
        tot = m.get("totals", {})
        if key == "cs":
            return 100.0 * float(tot["chair_s"])
        if key == "ci":
            return 100.0 * float(tot["chair_i"])
        if key == "f1":
            return 100.0 * float(tot["f1"])
    if r.benchmark in ("mmbench", "mmbench_circular") and key in ("overall", "perception", "reasoning"):
        return float(m["totals"][key]["acc"])
    if r.benchmark == "mathvista" and key == "acc":
        return 100.0 * float(m["accuracy_ci"]["point"])
    if key == "lat":
        return float(r.prov["latency_ms_mean"])
    return None


_STATS = False          # when True, cell() returns (mean, sample std, n seeds) instead of (mean, n)


def cell(method: str, bench: str, split: str, decoding: str, key: str, arm: str,
         model: str = "llava", mnt: Optional[int] = None, template: Optional[str] = None,
         sysprompt: Optional[str] = None) -> Optional[Tuple[float, int]]:
    """Mean over seeds of one cell, and how many seeds; None if nothing ran."""
    vals: Dict[int, float] = {}
    for r in results():
        p = r.prov
        if r.method != method or r.benchmark != bench or r.split != split or r.decoding != decoding:
            continue
        if r.arm != arm or model not in p["model_id"].lower():
            continue
        if mnt is not None and p["max_new_tokens"] != mnt:
            continue
        # The protocol as the paper ran it: bare template, the released turn wrapper, the
        # LLaVA system prompt on LLaVA. Probe seeds (97-99, 997) and prompt/wrapper arms
        # are different experiments and must not be averaged into a paper cell.
        want_t = template or {"pope": "pope_v0_raw", "chair": "chair_v1"}.get(bench)
        # `wrapper_id` is absent from the oldest records, which predate it (all "released").
        if (want_t is not None and p["prompt_template_id"] != want_t) or \
                p.get("wrapper_id", "released") != "released":
            continue
        if not 42 <= r.seed <= 59:
            continue
        want_sp = sysprompt or ("llava_v1" if model == "llava" else None)
        if want_sp is not None and p["system_prompt_id"] != want_sp:
            continue
        if r.met.get("complete") is False:        # a 40-sample OOM probe is not a seed
            continue
        v = _metric(r, key)
        if v is not None:
            vals[r.seed] = v
    if not vals:
        return None
    if _STATS:
        sd = st.stdev(vals.values()) if len(vals) > 1 else 0.0
        return round(st.mean(vals.values()), 2), round(sd, 2), len(vals)
    return round(st.mean(vals.values()), 2), len(vals)


IB = "model=Salesforce/instructblip-vicuna-7b"
SK = "model=shikras/shikra-7b-delta-v1-0708"
# backbone, method -> (run method name, arm, extra filters)
ARMS = {
    (LLAVA, "sampling"): ("sampling", "sampling", {}), (LLAVA, "vcd"): ("vcd", "vcd", {}),
    (LLAVA, "icd"): ("icd", "icd", {}), (LLAVA, "causalmm"): ("causalmm", "causalmm", {}),
    (LLAVA, "sid"): ("sid", "sid", {}), (LLAVA, "fox"): ("fox", "fox", {}),
    (IBLIP, "sampling"): ("sampling_instructblip", f"sampling_instructblip {IB}", {"model": "instructblip"}),
    (IBLIP, "vcd"): ("vcd_instructblip", f"vcd_instructblip {IB}", {"model": "instructblip"}),
    (IBLIP, "icd"): ("icd_instructblip", f"icd_instructblip {IB}", {"model": "instructblip"}),
    (IBLIP, "fox"): ("fox_instructblip", f"fox_instructblip tau=0.2 {IB}", {"model": "instructblip"}),
    (SHIKRA, "sampling"): ("sampling_shikra", f"sampling_shikra mnt=10 {SK}", {"model": "shikra", "mnt": 10}),
    (SHIKRA, "fox"): ("fox_shikra", f"fox_shikra mnt=10 {SK}", {"model": "shikra", "mnt": 10}),
}


def ours_pope(backbone: str, method: str, split: str, key: str):
    if backbone == LLAVA and method == "opera":
        return cell("opera", "pope", split, "greedy", key, "opera mnt=10", mnt=10)
    a = ARMS.get((backbone, method))
    if not a:
        return None
    name, arm, kw = a
    return cell(name, "pope", split, "sampling", key, arm, **kw)


def ours_chair(backbone: str, method: str, key: str):
    if backbone == LLAVA and method == "opera":
        return cell("opera", "chair", "val2014_500", "greedy", key, "opera")
    a = ARMS.get((backbone, method))
    if not a:
        return None
    name, arm, kw = a
    kw = {k: v for k, v in kw.items() if k != "mnt"}
    if backbone == IBLIP and method == "fox":      # the CHAIR runs carry the same tau=0.2 arm
        pass
    if backbone == SHIKRA:
        arm = arm.replace(" mnt=10", "")
    return cell(name, "chair", "val2014_500", "sampling", key, arm, **kw)


def ours_greedy(method: str, metric: str, split: Optional[str] = None):
    arm = method
    if metric in ("cs", "ci"):
        return cell(method, "chair", "val2014_500", "greedy", metric, arm)
    if method == "opera":
        return cell("opera", "pope", split, "greedy", metric, "opera mnt=10", mnt=10)
    return cell(method, "pope", split, "greedy", metric, arm, mnt=1)


MME_SUBSETS = ("existence", "count", "position", "color")


def mme_four(method: str, arm: str) -> Optional[Dict[str, Tuple[float, float, int]]]:
    """LLaVA MME score per subset and the paper's Total (existence + count + position + color): mean, sample std, seeds."""
    per: Dict[int, List[float]] = {}
    for r in results():
        if r.benchmark != "mme" or r.method != method or r.arm != arm or not 42 <= r.seed <= 59:
            continue
        if r.met.get("complete") is False or "llava" not in r.prov["model_id"].lower():
            continue
        pc = r.met["per_category"]
        per[r.seed] = [float(pc[k]["score"]) for k in MME_SUBSETS]
    if not per:
        return None
    out: Dict[str, Tuple[float, float, int]] = {}
    cols = list(zip(*per.values()))
    for k, c in zip(MME_SUBSETS, cols):
        out[k] = (round(st.mean(c), 2), round(st.stdev(c) if len(c) > 1 else 0.0, 2), len(c))
    tot = [sum(v) for v in per.values()]
    out["total"] = (round(st.mean(tot), 2), round(st.stdev(tot) if len(tot) > 1 else 0.0, 2), len(tot))
    return out


def with_std(fn, *args, **kw):
    """Call one of the ours_* lookups and get (mean, std, n) instead of (mean, n)."""
    global _STATS
    _STATS = True
    try:
        return fn(*args, **kw)
    finally:
        _STATS = False


def build() -> Dict[str, object]:
    out: Dict[str, object] = {}
    out["table1"] = {b: {m: [ours_pope(b, m, s, "acc") for s in SPLITS] for m in METHODS} for b in (LLAVA, IBLIP, SHIKRA)}
    out["table8"] = {b: {m: [ours_pope(b, m, s, "f1") for s in SPLITS] for m in METHODS} for b in (LLAVA, IBLIP, SHIKRA)}
    out["table2"] = {b: {m: [ours_chair(b, m, "cs"), ours_chair(b, m, "ci")] for m in METHODS} for b in (LLAVA, IBLIP, SHIKRA)}
    g: Dict[str, List] = {}
    for m in T9:
        row = []
        for s in SPLITS:
            row += [ours_greedy(m, "acc", s), ours_greedy(m, "f1", s)]
        row += [ours_greedy(m, "cs"), ours_greedy(m, "ci")]
        g[m] = row
    out["table9"] = g
    return out


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def _tint(paper: Optional[float], ours: Optional[float], scale: float) -> str:
    if paper is not None:
        a = AGREE[_CUR["id"]]
        if ours is None:
            a[3] += 1
        else:
            a[0 if abs(ours - paper) <= scale else 1 if abs(ours - paper) <= 3 * scale else 2] += 1
    if paper is None or ours is None:
        return ""
    d = abs(ours - paper)
    if d <= scale:
        return "background:#D5EBDD"          # within tolerance
    if d <= 3 * scale:
        return "background:#F6E3C2"
    return "background:#F4D0CD"


def _fmt(v: Optional[Tuple[float, int]]) -> str:
    return "–" if v is None else f"{v[0]:.2f}"


#: table id -> [within tolerance, middle, far, no ours]; filled while the tables render.
AGREE: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0])
_CUR = {"id": ""}


def paper_table(title_rows: Sequence[Sequence[Tuple[str, int]]], rows: Sequence[Tuple[str, Sequence[Tuple[Optional[float], Optional[Tuple[float, int]]]]]],
                scale: float, first_w: int = 15) -> str:
    """A paper-layout table: header rows of (label, colspan); each value cell is a paper|ours pair."""
    head = ""
    for hr in title_rows:
        head += "<tr>" + "".join(f'<th colspan="{span}" style="text-align:center">{html.escape(lab)}</th>' for lab, span in hr) + "</tr>\n"
    body = ""
    for lab, cells in rows:
        tds = ""
        for paper, ours in cells:
            pv = "–" if paper is None else f"{paper:.2f}"
            tds += f'<td style="text-align:right;color:#46566A">{pv}</td>'
            tds += f'<td style="text-align:right;font-weight:600;{_tint(paper, ours[0] if ours else None, scale)}">{_fmt(ours)}</td>'
        body += f'<tr><td style="font-weight:600">{html.escape(lab)}</td>{tds}</tr>\n'
    return f'<table style="font-size:24px;padding:4px 6px;width:100%">\n{head}{body}</table>'


def _group_head(groups: Sequence[Tuple[str, Sequence[str]]]) -> List[List[Tuple[str, int]]]:
    """Two header rows plus the Paper/Ours row: groups -> [(group, [sublabels])]."""
    r1 = [("Method", 1)] + [(g, 2 * len(subs)) for g, subs in groups]
    r2 = [("", 1)] + [(s, 2) for _, subs in groups for s in subs]
    r3 = [("", 1)] + [(x, 1) for _, subs in groups for _ in subs for x in ("Paper", "Ours")]
    return [r1, r2, r3]


_PAD = "padding:6px 4px;"


def _tighten(table: str) -> str:
    """Narrow every cell's padding. The viewer's default (0.6em each side) made Table 1's
    18 numeric columns wider than the slide: Shikra's Adv column was cut off."""
    def fix(m: "re.Match[str]") -> str:
        tag, attrs = m.group(1), m.group(2)
        if 'style="' in attrs:
            return f"<{tag}{attrs.replace('style=\"', 'style=\"' + _PAD, 1)}>"
        return f'<{tag}{attrs} style="{_PAD}">'
    return re.sub(r"<(td|th)((?:\s[^>]*)?)>", fix, table)


def slide(id_: str, eyebrow: str, title: str, table: str, legend: str, aside: str) -> str:
    table = _tighten(table)
    return f'''<section id="{id_}" class="light" data-transition="fade">
<p class="eyebrow">{html.escape(eyebrow)}</p>
<h2 style="font-size:52px;margin-bottom:28px">{html.escape(title)}</h2>
{table}
<p class="note" style="margin-top:20px;font-size:24px">{legend}</p>
<aside>{html.escape(aside)}</aside>
</section>
'''


LEGEND = ('Mỗi ô là Paper (xám) rồi Ours (đậm). Nền xanh: lệch trong dung sai, vàng: lệch vừa, đỏ: lệch lớn. '
          '"–": chưa chạy hoặc bất khả thi.')


def slides_t1_t8_t2(data: Dict[str, object]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    bk = (("LLaVA-1.5", LLAVA), ("InstructBLIP", IBLIP), ("Shikra", SHIKRA))
    for tid, name, paper, key, scale in (("t1", "Table 1 · POPE accuracy", T1, "table1", 1.0),
                                         ("t8", "Table 8 · POPE F1", T8, "table8", 1.0)):
        _CUR["id"] = tid
        rows = []
        for m in METHODS:
            cells = []
            for _, b in bk:
                for i in range(3):
                    cells.append((paper[b][m][i], data[key][b][m][i]))
            rows.append((LABEL[m], cells))
        head = _group_head([(n, ("Ran", "Pop", "Adv")) for n, _ in bk])
        out[tid] = slide(tid, name.upper(), name.split(" · ")[1] + ": paper và ours", paper_table(head, rows, scale), LEGEND,
                         "Ours: trung bình các seed hiện có (LLaVA 3 đến 10 seed; InstructBLIP và Shikra 3 seed). "
                         "InstructBLIP dùng tau 0.2 của paper (release mặc định 0.15). Shikra dùng giao thức 10 token "
                         "(1 token cho Sampling adversarial 64.6). OPERA LLaVA dùng giao thức 10 token của OPERA. "
                         "SID, CausalMM trên InstructBLIP và Shikra, và OPERA trên hai backbone này, chưa chạy hoặc không xác định được.")
    _CUR["id"] = "t2"
    rows = []
    for m in METHODS:
        cells = []
        for _, b in bk:
            for i in range(2):
                cells.append((T2[b][m][i], data["table2"][b][m][i]))
        rows.append((LABEL[m], cells))
    head = _group_head([(n, ("CS", "CI")) for n, _ in bk])
    out["t2"] = slide("t2", "TABLE 2 · CHAIR", "CHAIR: paper và ours", paper_table(head, rows, 2.0), LEGEND,
                      "CHAIR_S và CHAIR_I tính theo phần trăm, thấp hơn là tốt hơn. 500 ảnh val2014 của paper không được nêu tên, "
                      "nên mức tuyệt đối lệch tới 5.20 điểm giữa các lần rút ảnh. OPERA LLaVA: đủ 500 ảnh, một seed (CHAIR_S 51.20, khoảng 95% từ 46.8 đến 55.6, chứa 49.00).")
    return out


def slide_t9(data: Dict[str, object]) -> str:
    _CUR["id"] = "t9"
    rows = [(LABEL[m], [(T9[m][i], data["table9"][m][i]) for i in range(8)]) for m in T9]
    head = [[("Method", 1), ("Random", 4), ("Popular", 4), ("Adversarial", 4), ("CHAIR", 4)],
            [("", 1)] + [(x, 2) for x in ("Acc", "F1") * 3 + ("CS", "CI")],
            [("", 1)] + [(x, 1) for _ in range(8) for x in ("Paper", "Ours")]]
    return slide("t9", "TABLE 9 · GREEDY", "Giải mã tham lam trên LLaVA-1.5: paper và ours", paper_table(head, rows, 1.0), LEGEND,
                 "Ours: một seed (giải mã tham lam là xác định). OPERA dùng giao thức 10 token trên POPE. "
                 "Các hàng VCD và SID lệch bản lưu 1 đến 10 mẫu trên 200 khi chạy lại do host Kaggle, không do code (V21).")


def pc(p: Optional[float], o: Optional[Tuple[float, int]]):
    return (p, o)


def build2() -> Dict[str, object]:
    out: Dict[str, object] = {}
    QW, IV = "model=Qwen/Qwen3-VL-8B-Instruct", "model=OpenGVLab/InternVL3-8B-hf"
    t10: Dict[str, Dict[str, List]] = {}
    for bb, tag, mid, mk in (("Qwen3-VL-8B", "qwen3vl", QW, "qwen3-vl"), ("InternVL3-8B", "internvl3", IV, "internvl3")):
        rows: Dict[str, List] = {}
        for m in ("sampling", "vcd", "sid", "fox"):
            if m in ("vcd", "sid"):
                rows[m] = [None, None, None, None]
                continue
            name = f"{m}_{tag}"
            arm = f"{name} {mid}"
            rows[m] = [cell(name, "pope", "adversarial", "sampling", "acc", arm, model=mk),
                       cell(name, "pope", "adversarial", "sampling", "f1", arm, model=mk),
                       cell(name, "chair", "val2014_500", "sampling", "cs", arm, model=mk),
                       cell(name, "chair", "val2014_500", "sampling", "ci", arm, model=mk)]
        if tag == "qwen3vl":
            for m in ("sampling", "fox"):
                name = f"{m}_{tag}"
                arm = f"{name} {mid}"
                rows[f"{m}_oneword"] = [cell(name, "pope", "adversarial", "sampling", "acc", arm, model=mk, template="pope_causalmm"),
                                        cell(name, "pope", "adversarial", "sampling", "f1", arm, model=mk, template="pope_causalmm"),
                                        None, None]
        t10[bb] = rows
    out["table10"] = t10
    out["table11"] = {
        "mmbench": {m: [cell(m, "mmbench", "dev", "sampling", k, m) for k in ("overall", "reasoning", "perception")] for m in ("sampling", "vcd", "fox")},
        "circular": {m: [cell(m, "mmbench_circular", "dev", "sampling", k, m) for k in ("overall", "reasoning", "perception")] for m in ("sampling", "vcd", "fox")},
        "mathvista": {"LLaVA-1.5 Sampling": cell("sampling", "mathvista", "testmini_mc500", "sampling", "acc", "sampling"),
                      "LLaVA-1.5 + Fox": cell("fox", "mathvista", "testmini_mc500", "sampling", "acc", "fox"),
                      "Qwen3-VL Sampling": None, "Qwen3-VL + Fox": None},
    }
    def anc(a, key, bench):
        arm = "fox" if a == "both" and bench == "pope" else f"fox anc={a}"
        arm = f"fox anc={a}"
        return cell("fox", bench, "adversarial" if bench == "pope" else "val2014_500", "sampling", key, arm)
    out["table12"] = {a: ([anc(a, "acc", "pope"), anc(a, "f1", "pope"), anc(a, "cs", "chair"), anc(a, "ci", "chair")] if a != "y_prev" else [None] * 4)
                      for a in T12}
    def fuse(f, key):
        return cell("fox", "chair", "val2014_500", "sampling", key, "fox" if f == "hybrid" else f"fox fuse={f}")
    out["table14"] = {f: [fuse(f, "cs"), fuse(f, "ci"), fuse(f, "f1")] for f in T14}
    out["table7"] = {a: [cell("fox", "pope", "adversarial", "greedy", "acc", "fox" if a == 2 else f"fox alpha={a}", mnt=1),
                         cell("fox", "pope", "adversarial", "greedy", "f1", "fox" if a == 2 else f"fox alpha={a}", mnt=1)] for a in T7}
    def lat(m, mnt=1):
        if m == "opera":
            return cell("opera", "pope", "adversarial", "greedy", "lat", "opera mnt=10", mnt=10) if mnt == 10 else None
        if mnt == 10:
            return None                       # only OPERA was timed at 10 tokens
        return cell(m, "pope", "adversarial", "sampling", "lat", m, mnt=1)
    out["table6"] = {m: [lat(m, 1), lat(m, 10), ours_pope(LLAVA, m, "adversarial", "acc")] for m in T6}
    ib, sk = IB, SK
    out["table15"] = {
        "LLaVA-1.5": [cell("fox", "pope", "adversarial", "sampling", "acc", "fox L=2-13"), cell("fox", "pope", "adversarial", "sampling", "acc", "fox L=3-15")],
        "InstructBLIP": [cell("fox_instructblip", "pope", "adversarial", "sampling", "acc", f"fox_instructblip tau=0.2 {ib}", model="instructblip")] * 2,
        "Shikra": [cell("fox_shikra", "pope", "adversarial", "sampling", "acc", f"fox_shikra {sk}", model="shikra"),
                   cell("fox_shikra", "pope", "adversarial", "sampling", "acc", f"fox_shikra L=3-11 {sk}", model="shikra")],
        "Qwen3-VL-8B": [cell("fox_qwen3vl", "pope", "adversarial", "sampling", "acc", f"fox_qwen3vl {QW}", model="qwen3-vl")] * 2,
        "InternVL3-8B": [cell("fox_internvl3", "pope", "adversarial", "sampling", "acc", f"fox_internvl3 {IV}", model="internvl3"),
                         cell("fox_internvl3", "pope", "adversarial", "sampling", "acc", f"fox_internvl3 L=3-12 {IV}", model="internvl3")],
    }
    d13 = json.load(open(REPO / "results" / "reports" / "diagnostics_r13.json"))["table13"]
    out["table13"] = d13
    return out


def _row(label, pairs, scale):
    tds = ""
    for paper, ours in pairs:
        pv = "–" if paper is None else f"{paper:.2f}"
        tds += f'<td style="text-align:right;color:#46566A">{pv}</td>'
        tds += f'<td style="text-align:right;font-weight:600;{_tint(paper, ours[0] if ours else None, scale)}">{_fmt(ours)}</td>'
    return f'<tr><td style="font-weight:600">{html.escape(label)}</td>{tds}</tr>\n'


def slides_rest(d1: Dict[str, object], d2: Dict[str, object]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    # Table 10 (and its extract, Table 3)
    _CUR["id"] = "t10"
    rows = []
    for bb in ("Qwen3-VL-8B", "InternVL3-8B"):
        for m in ("sampling", "vcd", "sid", "fox"):
            rows.append((f"{bb} · {LABEL.get(m, m) if m != 'fox' else 'Fox'}" if m != "fox" else f"{bb} · Fox",
                         [(T10[bb][m][i], d2["table10"][bb][m][i]) for i in range(4)]))
            if bb == "Qwen3-VL-8B" and m == "fox":
                for mm in ("sampling", "fox"):
                    rows.append((f"{bb} · {'Sampling' if mm == 'sampling' else 'Fox'} + một từ",
                                 [(None, d2["table10"][bb][f"{mm}_oneword"][i]) for i in range(4)]))
    head = [[("Backbone · Method", 1), ("POPE Acc", 2), ("POPE F1", 2), ("CHAIR_S", 2), ("CHAIR_I", 2)],
            [("", 1)] + [(x, 1) for _ in range(4) for x in ("Paper", "Ours")]]
    tb = paper_table(head, rows, 1.5)
    out["t10"] = slide("t10", "TABLE 10 (VÀ TABLE 3) · BACKBONE MỚI", "Qwen3-VL và InternVL3: paper và ours", tb,
                       LEGEND + " Hàng \"+ một từ\": biến thể có nhãn với câu lệnh một từ, không có trong paper (DEVIATIONS 3.25).",
                       "Hai hàng một từ chạy sau khi thấy khoảng cách POPE của Qwen3-VL (30% câu trả lời là token Based). VCD và SID chưa port sang hai backbone này. "
                       "InternVL3 chưa chạy lại với câu lệnh một từ. Table 3 là bản trích của Table 10.")
    # Table 11
    _CUR["id"] = "t11"
    rows = []
    for m in ("sampling", "vcd", "fox"):
        rows.append((f"MMBench · {LABEL[m] if m != 'fox' else 'Fox'}", [(T11_MMB[m][i], d2["table11"]["mmbench"][m][i]) for i in range(3)]))
    for m in ("sampling", "vcd"):
        rows.append((f"MMBench CircularEval · {LABEL[m]}", [(None, d2["table11"]["circular"][m][i]) for i in range(3)]))
    for k, v in T11_MV.items():
        rows.append((f"MathVista · {k}", [(v, d2["table11"]["mathvista"][k]), (None, None), (None, None)]))
    head = [[("Benchmark · Method", 1), ("Overall / Acc", 2), ("Reasoning", 2), ("Perception", 2)],
            [("", 1)] + [(x, 1) for _ in range(3) for x in ("Paper", "Ours")]]
    out["t11"] = slide("t11", "TABLE 11 · MMBENCH VÀ MATHVISTA", "MMBench và MathVista: paper và ours", paper_table(head, rows, 2.0), LEGEND,
                       "MMBench: dev 4377 câu, một lượt. CircularEval là biến thể đã khai (DEVIATIONS 3.22), không có trong paper. "
                       "MathVista: 500 câu trắc nghiệm, 10 seed; mức 19.53 của paper rất khác 34.4 của ta và chưa giải thích được. Qwen3-VL trên MathVista chưa chạy.")
    # Table 12 (= Table 4)
    _CUR["id"] = "t12"
    names = {"random": "Random token", "mean_all": "Mean-pool (all tokens)", "x_last": "x_last only", "y_prev": "y_(t-1) only", "both": "x_last + y_(t-1) (Ours)"}
    rows = [(names[a], [(T12[a][i], d2["table12"][a][i]) for i in range(4)]) for a in T12]
    head = [[("Query position Q", 1), ("Acc", 2), ("F1", 2), ("CHAIR_S", 2), ("CHAIR_I", 2)], [("", 1)] + [(x, 1) for _ in range(4) for x in ("Paper", "Ours")]]
    out["t12"] = slide("t12", "TABLE 4 VÀ TABLE 12 · VỊ TRÍ TRUY VẤN", "Vị trí truy vấn trên LLaVA-1.5: paper và ours", paper_table(head, rows, 1.5), LEGEND,
                       "Table 4 và 12 trong paper có cùng số liệu. Acc và F1 của ta tính trên POPE-adversarial, 3 seed; hàng y_(t-1) only chưa chạy.")
    # Table 14
    _CUR["id"] = "t14"
    rows = [({"fixed": "Always fixed (lambda = alpha)", "dynamic": "Always dynamic (lambda = d_t)", "hybrid": "Hybrid, Eq. (7)"}[f],
             [(T14[f][i], d2["table14"][f][i]) for i in range(3)]) for f in T14]
    head = [[("Fusion strategy", 1), ("CHAIR_S", 2), ("CHAIR_I", 2), ("F1", 2)], [("", 1)] + [(x, 1) for _ in range(3) for x in ("Paper", "Ours")]]
    out["t14"] = slide("t14", "TABLE 14 · CHIẾN LƯỢC FUSION", "Chiến lược fusion: paper và ours", paper_table(head, rows, 1.5), LEGEND,
                       "F1 của ta là F1 mức đối tượng trong CHAIR (precision và recall của các đối tượng được nêu); paper không nói F1 này đo trên benchmark nào, nên cột F1 có thể không cùng đại lượng.")
    # Table 7
    _CUR["id"] = "t7"
    rows = [(f"alpha = {a}", [(T7[a][i], d2["table7"][a][i]) for i in range(2)]) for a in T7]
    head = [[("Enhancement factor", 1), ("Mean Acc", 2), ("Mean F1", 2)], [("", 1)] + [(x, 1) for _ in range(2) for x in ("Paper", "Ours")]]
    out["t7"] = slide("t7", "TABLE 7 · ĐỘ NHẠY CỦA ALPHA", "Độ nhạy của alpha trên POPE: paper và ours", paper_table(head, rows, 1.0), LEGEND,
                      "Paper báo trung bình ba split; ta chỉ đo adversarial (giải mã tham lam, một seed), nên chỉ so được hình dạng: tăng mạnh từ alpha 0 lên 1 rồi bão hòa.")
    # Table 6
    _CUR["id"] = "t6"
    rows = []
    for m in T6:
        p = T6[m]
        rows.append((LABEL[m], [(p[0], d2["table6"][m][0]), (p[1], d2["table6"][m][1]), (p[2], d2["table6"][m][2])]))
    head = [[("Method", 1), ("1/token (ms)", 2), ("10/token (ms)", 2), ("ACC (%)", 2)], [("", 1)] + [(x, 1) for _ in range(3) for x in ("Paper", "Ours")]]
    t = paper_table(head, rows, 20.0)
    out["t6"] = slide("t6", "TABLE 6 · HIỆU NĂNG", "Độ trễ trên LLaVA-1.5: paper và ours", t, LEGEND,
                      "Paper đo trên 8 A100, ta đo trên 2 T4 nên mức tuyệt đối khác; chỉ tỉ lệ Fox trên Sampling là so được (paper 1.87 lần, ta khoảng 2.03 lần). "
                      "Độ trễ 10 token của ta chỉ có cho OPERA (giao thức 10 token); các phương pháp còn lại chưa đo ở 10 token.")
    # Table 15
    _CUR["id"] = "t15"
    rows_html = ""
    for mdl, (mw, ma, aw, aa) in T15.items():
        o = d2["table15"][mdl]
        rows_html += (f'<tr><td style="font-weight:600">{mdl}</td><td>{mw}</td>'
                      f'<td style="text-align:right;color:#46566A">{ma:.2f}</td><td style="text-align:right;font-weight:600;{_tint(ma, o[0][0] if o[0] else None, 1.0)}">{_fmt(o[0])}</td>'
                      f'<td>{aw}</td><td style="text-align:right;color:#46566A">{aa:.2f}</td>'
                      f'<td style="text-align:right;font-weight:600;{_tint(aa, o[1][0] if o[1] else None, 1.0)}">{_fmt(o[1])}</td></tr>\n')
    tb = ('<table style="font-size:24px;padding:4px 6px;width:100%">\n<tr><th>Model</th><th>Manual window</th><th colspan="2" style="text-align:center">Manual Acc</th>'
          '<th>Automatic window</th><th colspan="2" style="text-align:center">Automatic Acc</th></tr>\n'
          '<tr><th></th><th></th><th>Paper</th><th>Ours</th><th></th><th>Paper</th><th>Ours</th></tr>\n' + rows_html + '</table>')
    out["t15"] = slide("t15", "TABLE 15 · CỬA SỔ THỦ CÔNG VÀ TỰ ĐỘNG", "Cửa sổ layer: paper và ours", tb, LEGEND,
                       "POPE-adversarial. Ours là trung bình 3 seed. Với InstructBLIP và Qwen3-VL hai cửa sổ trùng nhau nên ta có một số cho cả hai. "
                       "Shikra: cả hai cửa sổ chạy với POPE một token (Sampling một token thấp hơn nhiều giao thức 10 token), nên mức tuyệt đối thấp. "
                       "Qwen3-VL dùng câu hỏi trần (xem Table 10). LLaVA: ta chưa chạy cửa sổ tự động L3-15.")
    # Table 13
    t13 = d2["table13"]
    keys = (("Visual tokens, m_vis", "m_vis"), ("Text tokens, m_txt", "m_txt"), ("System tokens, m_sys", "m_sys"))
    rows_html = ""
    for lab, k in keys:
        pv = T13[lab]
        ov = t13.get(k)
        rows_html += f'<tr><td style="font-weight:600">{lab}</td><td style="text-align:right;color:#46566A">≈ {pv:.2f}</td><td style="text-align:right;font-weight:600">{ov:.4f}</td></tr>\n'
    rows_html += '<tr><td style="font-weight:600">Tail ROC-AUC</td><td style="text-align:right;color:#46566A">1.00</td><td style="text-align:right;font-weight:600">0.1310 (trong mẫu); 0.8735 (giữ lại)</td></tr>\n'
    tb = ('<table style="font-size:28px;padding:8px 12px;width:100%">\n<tr><th>Token group / statistic</th><th>Paper</th><th>Ours</th></tr>\n' + rows_html + '</table>')
    out["t13"] = slide("t13", "TABLE 13 · NGUỒN PRIOR", "Chẩn đoán nguồn prior: paper và ours", tb,
                       "Ours: 3000 mẫu POPE-adversarial, 459 mẫu ảo giác, 32 layer × 32 đầu. Ba hệ số m của ta cộng đúng 1 (chia hết các khóa), của paper cộng 2.01.",
                       "Các m của ta phân hoạch tập khóa nên cộng thành 1; ba giá trị của paper cộng thành 2.01, nên chúng không thể cùng là phần của một tổng. "
                       "AUC cái đuôi của paper là 1.00 (tách hoàn hảo); của ta là 0.131 trong mẫu với trọng số Eq. 12 như viết và 0.8735 khi trọng số khớp trên nửa kia. "
                       "Bảng này bất khả thi tái lập theo nghĩa nghiêm ngặt vì định nghĩa trong paper tự mâu thuẫn (Eq. 13 chia cho mẫu số âm).")
    return out


SUMMARY_ROWS = (("t1", "Table 1 · POPE accuracy", "dung sai 1.0 điểm"), ("t2", "Table 2 · CHAIR", "dung sai 2.0 điểm; OPERA đủ 500 ảnh"),
                ("t12", "Table 4 và 12 · vị trí truy vấn", "dung sai 1.5; y_(t-1) chưa chạy"),
                ("t6", "Table 6 · độ trễ", "khác phần cứng: chỉ tỉ lệ so được"),
                ("t7", "Table 7 · alpha", "ours chỉ adversarial, paper là trung bình ba split"),
                ("t8", "Table 8 · POPE F1", "dung sai 1.0 điểm"), ("t9", "Table 9 · giải mã tham lam", "dung sai 1.0 điểm"),
                ("t10", "Table 3 và 10 · backbone mới", "bare question; hàng một từ không có số paper"),
                ("t11", "Table 11 · MMBench, MathVista", "dung sai 2.0; MathVista lệch 14 điểm"),
                ("t14", "Table 14 · fusion", "F1 có thể không cùng đại lượng"),
                ("t15", "Table 15 · cửa sổ layer", "Shikra chạy POPE một token"))


def slide_summary() -> str:
    rows = ""
    for tid, name, note in SUMMARY_ROWS:
        w, m, f, miss = AGREE[tid]
        both = w + m + f
        rows += (f'<tr><td style="font-weight:600">{name}</td><td style="text-align:right">{both}</td>'
                 f'<td style="text-align:right;background:#D5EBDD">{w}</td><td style="text-align:right;background:#F6E3C2">{m}</td>'
                 f'<td style="text-align:right;background:#F4D0CD">{f}</td><td style="text-align:right;color:#46566A">{miss}</td>'
                 f'<td style="color:#46566A;font-size:22px">{note}</td></tr>\n')
    tb = ('<table style="font-size:24px;padding:4px 8px;width:100%">\n<tr><th>Bảng</th><th>Ô so được</th><th>Khớp</th><th>Vừa</th><th>Lệch</th>'
          '<th>Chưa có</th><th>Ghi chú</th></tr>\n' + rows + '</table>')
    return slide("summary", "15 BẢNG CỦA PAPER · SỐ Ô KHỚP VỚI PAPER", "Mỗi bảng có bao nhiêu ô khớp paper", tb,
                 "Đếm tự động từ các slide sau: Khớp là lệch trong dung sai, Vừa là tới 3 lần dung sai, Lệch là hơn thế; Chưa có là ô paper có số mà ta chưa chạy. "
                 "Table 5 và Table 13 không có cột số so được (xem hai slide riêng).",
                 "Con số này đếm ô, không đếm bảng: một bảng nhiều ô khớp vẫn có thể sai ở đúng ô quan trọng nhất (hiệu ứng của Fox). Dung sai là lựa chọn của chúng tôi, không phải của paper. "
                 "Table 7 và Table 6 cho kết quả kém vì so khác đại lượng (trung bình ba split với adversarial; A100 với T4), không phải vì hiệu ứng sai.")


def slide_t5() -> str:
    tb = ('<table style="font-size:28px;padding:10px 14px;width:100%">\n<tr><th style="width:30%">Mục</th><th style="width:35%">Paper</th><th style="width:35%">Ours</th></tr>\n'
          '<tr><td style="font-weight:600">Nội dung bảng</td><td style="color:#46566A">Câu lệnh dùng cho giám khảo GPT-4V (không có số)</td><td>Câu lệnh dùng lại cho gpt-4.1-2025-04-14</td></tr>\n'
          '<tr><td style="font-weight:600">Giám khảo</td><td style="color:#46566A">GPT-4V (đã ngừng)</td><td>gpt-4.1, 50 ảnh, 100 lượt gọi, hai thứ tự</td></tr>\n'
          '<tr><td style="font-weight:600">Kết quả liên quan (Figure 6)</td><td style="color:#46566A">Fox hơn Sampling</td><td>Thứ tự của paper: Fox thấp hơn 0.50; đổi thứ tự: Fox cao hơn 1.32; trung bình hai thứ tự không tách khỏi 0</td></tr>\n</table>')
    return slide("t5", "TABLE 5 · PROMPT CỦA GIÁM KHẢO GPT-4V", "Table 5 là prompt, không phải số liệu", tb,
                 "Bất khả thi tái lập đúng nghĩa: giám khảo của paper không còn. Thiên lệch vị trí lớn hơn mọi hiệu ứng đo được.",
                 "Chi phí khoảng 0.39 đô la. Chỉ đo trên LLaVA-1.5 nên xu hướng theo backbone của Figure 6 không vẽ được.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--slides", type=Path)
    args = ap.parse_args()
    data = build()
    data2 = build2()
    if args.json:
        args.json.write_text(json.dumps({"a": data, "b": data2}, indent=1, ensure_ascii=False))
        print("wrote", args.json)
    if args.slides:
        d = args.slides / "project" / "slides"
        d.mkdir(parents=True, exist_ok=True)
        sl = slides_t1_t8_t2(data)
        sl["t9"] = slide_t9(data)
        sl.update(slides_rest(data, data2))
        sl["t5"] = slide_t5()
        sl["summary"] = slide_summary()
        print("AGREEMENT [within, middle, far, ours missing]:", {k: list(v) for k, v in sorted(AGREE.items())})
        for k, v in sl.items():
            (d / f"{k}.html").write_text(v, encoding="utf-8")
            print("wrote", d / f"{k}.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
