#!/usr/bin/env python3
"""Draft of the CS2229 presentation on the CS2203 template (python-pptx).

Run: PYTHONPATH=src python3 slides/build_cs2229_deck.py   (TEMPLATE=<path> to use another template).
The raw output still holds the template's unused media; slides/CS2229_draft.pptx is that file after the
pptx skill's clean.py. Cover and course name are placeholders ([TÊN MÔN HỌC], [Giảng viên], [Thành viên 2]).


Reuses the template's cover, table of contents and closing slide, builds every content slide on the
template's own frame (section label, title, rule, footer, page number), with native tables and a
native chart. Numbers: paper values and ours come from scripts/paper_tables.py (run files), the
rest from the docs the outline note cites; nothing is typed in that a document does not state.
"""
import copy
import os
import re
import sys

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO + "/scripts")
sys.path.insert(0, REPO + "/src")
import paper_tables as P  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NAVY, BLUE, GREY, INK = "14224A", "2552B0", "5F686F", "46525A"
CARD, STRIP = "F1F4FB", "E4EBF8"
GREEN, AMBER, RED = "D5EBDD", "F6E3C2", "F4D0CD"
FOOT = "CS2229 · Fox (ICML 2026)"


def rgb(h):
    return RGBColor.from_string(h)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def set_run(run, size, color=NAVY, bold=False, italic=False):
    f = run.font
    f.name, f.size, f.bold, f.italic = "Arial", Pt(size), bold, italic
    f.color.rgb = rgb(color)


def add_text(slide, x, y, w, h, paras, size=18, color=NAVY, bold=False, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, bullet=False, after=6, name=None):
    """paras: list of str | list of (text, {bold, color, size}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(after)
        runs = [(para, {})] if isinstance(para, str) else para
        for text, o in runs:
            r = p.add_run()
            r.text = text
            set_run(r, o.get("size", size), o.get("color", color), o.get("bold", bold), o.get("italic", False))
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", "285750")
            pPr.set("indent", "-285750")
            bu = etree.SubElement(pPr, qn("a:buChar"))
            bu.set("char", "•")
    return tb


def add_card(slide, x, y, w, h, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.06
    return s


def add_badge(slide, x, y, text, d=0.5, fill=BLUE):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    set_run(r, 20, "FFFFFF", True)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return s


def add_arrow(slide, x, y, w=0.5, h=0.4, fill=BLUE):
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def add_box(slide, x, y, w, h, lines, fill=CARD, color=NAVY, size=16, bold=False, align=PP_ALIGN.CENTER):
    add_card(slide, x, y, w, h, fill)
    return add_text(slide, x + 0.1, y + 0.05, w - 0.2, h - 0.1, lines, size=size, color=color, bold=bold,
                    align=align, anchor=MSO_ANCHOR.MIDDLE, after=2)


def cell_set(cell, text, size=15, bold=False, color=NAVY, fill=None, align=PP_ALIGN.LEFT):
    cell.text = ""
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    set_run(r, size, color, bold)
    cell.margin_left = cell.margin_right = Inches(0.08)
    cell.margin_top = cell.margin_bottom = Inches(0.04)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if fill:
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(fill)


def add_table(slide, x, y, w, col_w, rows, header_rows=1, size=15, row_h=0.45, name=None):
    """rows: list of list of str | (str, {fill, bold, color, align}). Returns the table."""
    nrows, ncols = len(rows), len(col_w)
    gf = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(row_h * nrows))
    if name:
        gf.name = name
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    scale = w / sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw * scale)
    for i in range(nrows):
        tbl.rows[i].height = Inches(row_h)
        for j in range(ncols):
            v = rows[i][j]
            text, o = (v, {}) if isinstance(v, str) else v
            head = i < header_rows
            cell_set(tbl.cell(i, j), text, o.get("size", size), o.get("bold", head or j == 0),
                     o.get("color", "FFFFFF" if head else NAVY),
                     o.get("fill", NAVY if head else (CARD if (i - header_rows) % 2 else "FFFFFF")),
                     o.get("align", PP_ALIGN.CENTER if (head or j > 0) else PP_ALIGN.LEFT))
    return tbl


FIG = os.path.join(REPO, "papers", "figures")
FML = os.path.join(REPO, "papers", "formulas")


def _alt(pic, text):
    pic._element.nvPicPr.cNvPr.set("descr", text)


def add_pic(slide, path, x, y, w, h, descr):
    """Picture fitted inside the box (x, y, w, h), aspect preserved, centred."""
    im = Image.open(path)
    ar = im.width / im.height
    pw, ph = (h * ar, h) if w / h > ar else (w, w / ar)
    pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic.name = os.path.basename(path)
    _alt(pic, descr)
    return pic


def fig(slide, n, x, y, w, h, descr):
    return add_pic(slide, os.path.join(FIG, f"fig_{n:02d}.png"), x, y, w, h, f"Figure {n} của paper: {descr}")


def formula(slide, name, x, y, w, scale=1.35, align="left", descr=None):
    """A LaTeX-typeset formula (PNG from render_formulas.py), natural size * scale, shrunk to fit width w.
    Returns its height in inches so the caller can stack formulas."""
    path = os.path.join(FML, f"{name}.png")
    im = Image.open(path)
    wi, hi = im.width / 400 * scale, im.height / 400 * scale
    if wi > w:
        hi, wi = hi * w / wi, w
    pic = slide.shapes.add_picture(path, Inches(x if align == "left" else x + (w - wi) / 2), Inches(y), Inches(wi), Inches(hi))
    pic.name = name
    _alt(pic, descr or f"Công thức {name}")
    return hi


def caption(slide, x, y, w, text, size=13):
    return add_text(slide, x, y, w, 0.4, [text], size=size, color=GREY, after=0)


def tint(paper, ours, tol):
    if paper is None or ours is None:
        return None
    d = abs(ours - paper)
    return GREEN if d <= tol else AMBER if d <= 3 * tol else RED


def fmt(v):
    return "–" if v is None else f"{v:.2f}".replace(".", ",")


def panel(name):
    return os.path.join(FIG, "panels", f"{name}.png")


def figpath(n):
    return os.path.join(FIG, f"fig_{n:02d}.png")


def fig_slide(eyebrow, title, img, descr, cap, bullets, notes, ours=None, fw=7.7):
    """One figure, one idea: the picture on the left, the paper's reading of it on the right."""
    s = new_slide(eyebrow, title, notes)
    add_pic(s, img, 0.89, 1.95, fw, 4.5, descr)
    caption(s, 0.89, 6.5, fw, cap)
    if bullets:
        x = 0.89 + fw + 0.25
        w = 12.45 - x
        add_card(s, x, 1.95, w, 4.5, STRIP)
        add_text(s, x + 0.2, 2.1, w - 0.4, 3.2, bullets, size=16, color=NAVY, bullet=True, after=8)
        if ours:
            add_text(s, x + 0.2, 5.4, w - 0.4, 1.0, [[("Ours: ", {"bold": True, "color": BLUE}), (ours, {})]], size=15, color=NAVY, after=0)
    return s


def pe_table(s, groups, rows, tol, y=1.95, first_w=2.6, size=15, row_h=0.42, name=None):
    """Paper | Ours pair of columns per group. rows: (label, [(paper, (ours, n) | None) ...])."""
    w = 11.56
    n = len(groups)
    rr = [[""] + [g if k == 0 else "" for g in groups for k in (0, 1)], [""] + ["Paper", "Ours"] * n]
    for label, pairs in rows:
        row = [label]
        for pv, o in pairs:
            ov = o[0] if isinstance(o, tuple) else o
            row += [(fmt(pv), {"color": GREY, "bold": False}), (fmt(ov), {"bold": True, "fill": tint(pv, ov, tol) or "FFFFFF"})]
        rr.append(row)
    cw = [first_w] + [(w - first_w) / (2 * n)] * (2 * n)
    tbl = add_table(s, 0.89, y, w, cw, rr, header_rows=2, size=size, row_h=row_h, name=name)
    for g in range(n):
        tbl.cell(0, 1 + 2 * g).merge(tbl.cell(0, 2 + 2 * g))
    return tbl


LEG = "Nền ô Ours: xanh lệch ≤ dung sai, vàng ≤ 3 lần, đỏ hơn; “–”: paper hoặc nhóm không có số."


# --------------------------------------------------------------------------- #
# deck frame
# --------------------------------------------------------------------------- #
TEMPLATE = os.environ.get("TEMPLATE", os.path.expanduser(
    "~/Desktop/Workspace/CS2203/CS2203 · Phân loại món ăn.pptx"))
prs = Presentation(TEMPLATE)
N_ORIG = len(prs.slides)
THANKS_IDX = 27
SRC = {n: prs.slides[i] for n, i in (("cover", 0), ("toc", 1), ("content", 2), ("thanks", THANKS_IDX))}
LAYOUT = prs.slide_layouts[1]
page_no = [2]
PAGES = {}          # TOC key -> page numbers, filled by new_slide from the leading number of each title


def new_slide(eyebrow, title, notes):
    s = prs.slides.add_slide(LAYOUT)
    body = s.placeholders[101]._element
    body.getparent().remove(body)
    for shp in SRC["content"].shapes:
        if shp.name in ("TextBox 2", "Connector 3", "TextBox 4", "TextBox 5"):
            s.shapes._spTree.append(copy.deepcopy(shp._element))
    page_no[0] += 1
    for shp in s.shapes:
        if shp.name == "TextBox 2":
            shp.text_frame.paragraphs[0].runs[0].text = eyebrow
        elif shp.name == "TextBox 4":
            shp.text_frame.paragraphs[0].runs[0].text = FOOT
        elif shp.name == "TextBox 5":
            shp.text_frame.paragraphs[0].runs[0].text = str(page_no[0])
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.89), Inches(1.07), Inches(11.86), Inches(0.62)
    t.text_frame.text = ""
    r = t.text_frame.paragraphs[0].add_run()
    r.text = title
    set_run(r, 30, NAVY, True)
    s.notes_slide.notes_text_frame.text = notes
    m = re.match(r"(\d)(?:\.\d+)?\s", title)
    key = m.group(1) if m else ("ref" if title.startswith("Tài liệu") else ("A" if title.startswith("Phụ lục") else None))
    if key:
        PAGES.setdefault(key, []).append(page_no[0])
    return s


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
D1 = P.build()
D2 = P.build2()
SECTIONS = [
    ("1  Mở đầu", [("", "1")]),
    ("2  Công trình liên quan", [("", "2")]),
    ("3  Bài toán (Preliminary)", [("", "3")]),
    ("4  Phương pháp Fox", [("", "4")]),
    ("5  Thực nghiệm", [("", "5")]),
    ("6  Kết luận", [("", "6")]),
    ("Tài liệu tham khảo", [("", "ref")]),
    ("Phụ lục: hình và bảng bổ sung", [("", "A")]),
]


def pages(key):
    ps = PAGES[key]
    return str(ps[0]) if ps[0] == ps[-1] else f"{ps[0]}–{ps[-1]}"

OLD_BAND = "CS2203 · Xử lý ảnh và Thị giác máy tính"
for holder in list(prs.slide_layouts) + [prs.slide_master]:
    for shp in holder.shapes:
        if shp.has_text_frame:
            for para in shp.text_frame.paragraphs:
                for r in para.runs:
                    if "CS2203" in r.text:
                        r.text = r.text.replace(OLD_BAND, "CS2229 · [Tên môn học]").replace("CS2203", "CS2229")

# --------------------------------------------------------------------------- #
# cover
# --------------------------------------------------------------------------- #
cov = SRC["cover"]
for shp in cov.shapes:
    if shp.name == "Course":
        shp.text_frame.paragraphs[0].runs[0].text = "ĐỒ ÁN MÔN HỌC  ·  CS2229 – [TÊN MÔN HỌC]"
    elif shp.name == "Title":
        shp.text_frame.paragraphs[0].runs[0].text = "FOX: DISMANTLING PATHOLOGICAL SHORTCUTS"
        shp.text_frame.paragraphs[1].runs[0].text = "GIẢM ẢO GIÁC CHO LVLM  ·  ICML 2026"
    elif shp.name == "Team":
        ps = shp.text_frame.paragraphs
        ps[0].runs[1].text = "[Giảng viên hướng dẫn]"
        ps[1].runs[1].text = "Nguyễn Tuấn Kiệt  ·  MSHV 26848106"
        ps[2].runs[0].text = "\t\t\t[Thành viên 2]  ·  MSHV [..........]"
cov.notes_slide.notes_text_frame.text = "Fox (ICML 2026): khung nhân quả giảm ảo giác đối tượng cho LVLM, không huấn luyện lại."

# --------------------------------------------------------------------------- #
# paper flow: 1 Introduction
# --------------------------------------------------------------------------- #
EB1, EB2, EB3, EB4, EB5, EB6 = "1 · MỞ ĐẦU", "2 · CÔNG TRÌNH LIÊN QUAN", "3 · BÀI TOÁN (PRELIMINARY)", "4 · PHƯƠNG PHÁP FOX", "5 · THỰC NGHIỆM", "6 · KẾT LUẬN"

# 1.1 ------------------------------------------------------------------------
s = new_slide(EB1, "1.1 Ảo giác đối tượng trong LVLM",
              "• LVLM mô tả hoặc trả lời nêu vật thể không có trong ảnh\n• Hướng suy luận (inference-time): PAI, VCD, ICD, OPERA, SID\n• Fox: không huấn luyện lại, can thiệp khi giải mã")
add_text(s, 0.89, 1.95, 11.5, 0.4, ["Định nghĩa"], size=20, bold=True, color=BLUE, after=0)
formula(s, "f_hallu", 0.89, 2.45, 11.0, scale=1.4, align="center")
add_card(s, 0.89, 3.7, 11.56, 2.7, STRIP)
add_text(s, 1.14, 3.85, 11.1, 2.5,
         ["LVLM sinh văn bản nêu vật thể không có trong ảnh (object hallucination)",
          "Hướng phổ biến lúc suy luận: tăng chú ý thị giác (PAI), tương phản đầu vào (VCD, ICD), phạt tự tin quá mức (OPERA, SID)",
          "Fox: không huấn luyện lại; can thiệp có chọn lọc vào cấu trúc chú ý lúc giải mã"], size=18, color=NAVY, bullet=True, after=10)

# 1.2 ------------------------------------------------------------------------
s = new_slide(EB1, "1.2 Giả định cường độ chú ý",
              "• Giả định: ảo giác do chú ý thị giác quá ít\n• m_V,tail: khối lượng chú ý lên token ảnh, trung bình trên `tail` bước giải mã cuối\n• Câu hỏi: mẫu ảo giác có m_V,tail thấp hơn mẫu đúng không?")
add_text(s, 0.89, 1.95, 11.56, 3.0,
         ["Giả định (attention intensity assumption): ảo giác xuất hiện khi mô hình chú ý quá ít vào ảnh",
          "Hệ quả của giả định: tăng chú ý thị giác (PAI), hoặc triệt prior ngôn ngữ (VCD)",
          "m_V,tail = khối lượng chú ý lên token ảnh, trung bình trên `tail` bước giải mã cuối",
          "Câu hỏi kiểm tra: mẫu ảo giác có m_V,tail thấp hơn mẫu đúng không?"], size=22, color=NAVY, bullet=True, after=14)

# 1.3 ------------------------------------------------------------------------
fig_slide(EB1, "1.3 Phản chứng cho giả định (Figure 1a)", panel("fig_01a"), "Figure 1a: m_V,tail của mẫu đúng và mẫu ảo giác",
          "Hình 1(a) của paper", ["Boxplot và histogram của m_V,tail chồng lên nhau", "Không có khác biệt có ý nghĩa thống kê giữa mẫu đúng và mẫu ảo giác", "Cường độ chú ý thị giác toàn cục không phân biệt được ảo giác"],
          "• Fig 1a: boxplot và histogram m_V,tail của mẫu đúng (Faithful) và ảo giác (Hallucinated)\n• Hai phân bố chồng lên nhau: cường độ toàn cục không phân biệt\n• Chi tiết ở Appendix A.1")

# 1.4 ------------------------------------------------------------------------
fig_slide(EB1, "1.4 Hai cửa sổ tính m_V,tail (Figure 12)", figpath(12), "Figure 12: phân bố m_V,tail với cửa sổ làm mượt (tail=32) và tức thời (tail=1)",
          "Hình 12 của paper (Appendix A.1)", ["(a) cửa sổ làm mượt, tail = 32: hiệu H − N = +0,0013", "(b) cửa sổ tức thời, tail = 1: hiệu H − N = +0,0018", "Cả hai cửa sổ đều chồng lên nhau"],
          "• Fig 12a: tail=32, Normal 0,1653 ± 0,0086; Hallucination 0,1666 ± 0,0072\n• Fig 12b: tail=1, Normal 0,1049; Hallucination 0,1067\n• Kết luận như Fig 1a", fw=7.9)

# 1.5 ------------------------------------------------------------------------
fig_slide(EB1, "1.5 Đỉnh chú ý ở system prompt (Figure 1b)", panel("fig_01b"), "Figure 1b: xác suất chú ý theo vị trí token, đỉnh ở vùng system",
          "Hình 1(b) của paper", ["Đỉnh chú ý nằm ở token system prompt (vùng System): đường tắt bệnh lý", "Global boost (PAI) không loại bỏ đỉnh này", "Inset: vùng system phóng to, so Baseline, Global boost, Ours"],
          "• Fig 1b: attention probability theo vị trí token tại bước quyết định\n• Vùng System, Image Tokens, User Query\n• Pathological shortcut: đỉnh ở system tokens\n• Global boost không xoá đỉnh; Ours giảm đỉnh", fw=8.8)

# 1.6 ------------------------------------------------------------------------
fig_slide(EB1, "1.6 Can thiệp có chọn lọc (Figure 1c)", panel("fig_01c"), "Figure 1c: tăng chú ý thô so với can thiệp cấu trúc tại các mediator rủi ro",
          "Hình 1(c) của paper", ["Baseline: tăng chú ý thô trên mọi head và layer", "Ours: can thiệp phẫu thuật tại các mediator rủi ro (risky mediators)", "Các head còn lại giữ nguyên"],
          "• Fig 1c: Baseline (coarse attention boosting) so với Ours (surgical causal intervention)\n• Chỉ các head rủi ro bị can thiệp", fw=8.8)

# 1.7 ------------------------------------------------------------------------
s = new_slide(EB1, "1.7 Đóng góp của paper",
              "• Chẩn đoán: m_sys, H_vis, điểm S\n• Can thiệp: bão hoà logit attention\n• Hợp nhất: cổng JSD giữa P_obs và P_do")
items = (("Chẩn đoán", "Xác định head rủi ro bằng điểm kết hợp S = m_sys · H_vis, tại bước quyết định"),
         ("Can thiệp", "Bão hoà logit attention của head rủi ro: L̃ = Π_dtype(L − γ)"),
         ("Hợp nhất", "Hai nhánh P_obs và P_do hoà giải bằng cổng dựa trên JSD"))
for k, (head, body) in enumerate(items):
    y = 2.0 + k * 1.5
    add_card(s, 0.89, y, 11.56, 1.3)
    add_badge(s, 1.1, y + 0.4, str(k + 1))
    add_text(s, 1.85, y + 0.12, 10.3, 0.45, [head], size=24, bold=True, after=0)
    add_text(s, 1.85, y + 0.65, 10.3, 0.55, [body], size=18, color=INK, after=0)

# 2 --------------------------------------------------------------------------
s = new_slide(EB2, "2.1 Công trình liên quan",
              "• Suy luận: VCD, ICD, OPERA, SID, PAI\n• Phân tích nhân quả: CausalMM, Huang et al. 2024a\n• Khác biệt: Fox can thiệp bên trong mạng, ở mức head")
cols = (("Giải mã lúc suy luận", ["VCD, ICD: tương phản đầu vào", "OPERA: phạt tự tin quá mức", "SID: tự xem xét lại", "PAI: tăng chú ý thị giác"]),
        ("Phân tích nhân quả", ["CausalMM", "Huang et al. 2024a", "Phản thực ở mức đầu vào"]),
        ("Fox", ["Can thiệp bên trong mạng", "Chọn lọc ở mức head", "Không huấn luyện lại"]))
for k, (head, body) in enumerate(cols):
    x = 0.89 + k * 3.92
    add_card(s, x, 2.0, 3.72, 4.2)
    add_text(s, x + 0.25, 2.15, 3.3, 0.5, [head], size=21, bold=True, color=BLUE, after=0)
    add_text(s, x + 0.25, 2.85, 3.3, 3.2, body, size=17, color=NAVY, bullet=True, after=8)

# 3 --------------------------------------------------------------------------
s = new_slide(EB3, "3.1 Đầu vào và đầu ra",
              "• Đầu vào X = (X_vis, X_sys, X_txt)\n• Đầu ra Y = {y_1..y_L}, sinh tự hồi quy\n• P(y_t | X, y_<t) = Softmax(F_θ(X, y_<t))")
y = 1.95
for label, note, name in (("Đầu vào", "ảnh · chỉ dẫn hệ thống (system prompt) · lịch sử văn bản", "f_input"),
                          ("Đầu ra", "chuỗi token, sinh tự hồi quy", "f_output"),
                          ("Mô hình", "xác suất token kế tiếp", "f_decode")):
    add_text(s, 0.89, y, 1.8, 0.4, [label], size=20, bold=True, color=BLUE, after=0)
    add_text(s, 2.8, y + 0.03, 9.0, 0.4, [note], size=16, color=GREY, after=0)
    y += 0.5 + formula(s, name, 0.89, y + 0.5, 11.0, scale=1.5, align="center") + 0.3

s = new_slide(EB3, "3.2 Attention logit và trọng số",
              "• L = QKᵀ/√d_k là attention logit của head (l, h)\n• A = Softmax(L) là trọng số chú ý\n• Fox sửa L, sau đó A")
formula(s, "f_attention", 0.89, 2.3, 11.5, scale=1.5, align="center")
add_card(s, 0.89, 4.1, 11.56, 2.2, STRIP)
add_text(s, 1.14, 4.25, 11.1, 1.9, ["L: attention logit của head h ở layer l; A: trọng số chú ý sau softmax",
                                     "Các token khoá chia thành ba nhóm: I_sys (system), I_vis (ảnh), I_txt (văn bản)"], size=19, color=NAVY, bullet=True, after=10)

s = new_slide(EB3, "3.3 Công thức nhân quả",
              "• H_S: mediator ổn định (bám bằng chứng thị giác)\n• H_R: mediator rủi ro, tách khỏi thị giác, khoá vào prior\n• Đường tắt X_sys → H_R → Y; đường trung thực X_vis → H → Y")
formula(s, "f_shortcut", 0.89, 2.05, 11.5, scale=1.45, align="center")
add_card(s, 0.89, 3.7, 11.56, 2.7, STRIP)
add_text(s, 1.14, 3.85, 11.1, 2.5, ["H_S: mediator ổn định, bám bằng chứng thị giác", "H_R: mediator rủi ro, tách khỏi thị giác và khoá vào prior của system prompt",
                                     "Đường tắt X_sys → H_R → Y đi vòng qua bằng chứng thị giác"], size=19, color=NAVY, bullet=True, after=10)

fig_slide(EB3, "3.4 Mô hình nhân quả: quan sát (Figure 2a)", panel("fig_02a"), "Figure 2a: SCM, X qua H_S và H_R đến Y_t, đường tắt màu đỏ",
          "Hình 2(a) của paper", ["X = {sys, vis, txt}", "H_S → Y_t: đường ổn định", "H_R → Y_t: đường tắt (đỏ)"],
          "• SCM quan sát: X → H_S → Y_t và X → H_R → Y_t\n• Mũi tên đỏ: đường tắt qua H_R", fw=7.0)
fig_slide(EB3, "3.5 Mô hình nhân quả: can thiệp (Figure 2b)", panel("fig_02b"), "Figure 2b: P_obs, P_do và Y_final",
          "Hình 2(b) của paper", ["do(H_R): can thiệp tại mediator rủi ro, cho P_do", "Y_final được hoà giải từ P_obs và P_do"],
          "• SCM can thiệp: do(H_R) cắt đường tắt\n• Y_final = hoà giải P_obs và P_do (Eq. 1: Y_final ~ Softmax(f_gate(z_obs, z_do)))", fw=7.0)

s = new_slide(EB3, "3.6 Ba câu hỏi nghiên cứu",
              "• RQ1 chẩn đoán, RQ2 can thiệp, RQ3 phối hợp hai nhánh")
for k, (head, body) in enumerate((("RQ1 · Chẩn đoán", "Head nào, ở bước nào, mang đường tắt?"), ("RQ2 · Can thiệp", "Làm thế nào cắt đường tắt mà giữ neo cấu trúc?"),
                                  ("RQ3 · Phối hợp", "Hoà giải P_obs và P_do khi hai nhánh xung đột ra sao?"))):
    y = 2.0 + k * 1.5
    add_card(s, 0.89, y, 11.56, 1.3)
    add_badge(s, 1.1, y + 0.4, str(k + 1))
    add_text(s, 1.85, y + 0.12, 10.3, 0.45, [head], size=24, bold=True, after=0)
    add_text(s, 1.85, y + 0.65, 10.3, 0.55, [body], size=18, color=INK, after=0)

# 4 --------------------------------------------------------------------------
s = fig_slide(EB4, "4.1 Tổng quan Fox (Figure 4)", figpath(4), "Figure 4: khung tổng quan của Fox",
              "Hình 4 của paper: (1) chẩn đoán nhân quả · (2) can thiệp bằng bão hoà số học · (3) giải mã thích nghi", None,
              "• Bước 1: chẩn đoán nút rủi ro bằng m_sys và H_vis\n• Bước 2: can thiệp logit bằng bão hoà số học\n• Bước 3: giải mã thích nghi, cổng JSD\n• Đọc theo ba khối của hình ở các slide sau", fw=11.56)

s = new_slide(EB4, "4.2 Insight I: lệch cấu trúc động",
              "• Ảo giác là lệch cấu trúc động (dynamic structural misalignment)\n• Định vị hai trục: thời gian (bước nào) và không gian (head nào)")
add_text(s, 0.89, 1.95, 11.56, 0.5, ["Ảo giác là lệch cấu trúc động, không phải thiếu chú ý"], size=22, bold=True, color=NAVY, after=0)
for k, (head, body) in enumerate((("Trục thời gian", "Bước giải mã nào?  Q = {x_last, y_(t−1)}"), ("Trục không gian", "Head nào?  Điểm S = m_sys · H_vis"))):
    x = 0.89 + k * 5.9
    add_card(s, x, 2.8, 5.66, 2.6)
    add_text(s, x + 0.3, 2.95, 5.1, 0.5, [head], size=24, bold=True, color=BLUE, after=0)
    add_text(s, x + 0.3, 3.75, 5.1, 1.5, [body], size=20, color=NAVY, after=0)

s = new_slide(EB4, "4.3 Trục thời gian: bước quyết định",
              "• x_last: token cuối của tiền tố, multimodal handshake\n• y_(t−1): token vừa sinh, autoregressive anchor\n• Q = {x_last, y_(t−1)} là tập truy vấn")
for k, (head, body) in enumerate((("x_last", "Token cuối của tiền tố: nơi ảnh và văn bản gặp nhau (multimodal handshake)"), ("y_(t−1)", "Token vừa sinh: neo của giải mã tự hồi quy (autoregressive anchor)"))):
    x = 0.89 + k * 5.9
    add_card(s, x, 2.2, 5.66, 3.0)
    add_text(s, x + 0.3, 2.35, 5.1, 0.6, [head], size=28, bold=True, color=BLUE, after=0)
    add_text(s, x + 0.3, 3.2, 5.1, 1.9, [body], size=20, color=NAVY, after=0)
add_text(s, 0.89, 5.6, 11.56, 0.7, ["Tập truy vấn: Q = {x_last, y_(t−1)}"], size=20, bold=True, color=NAVY, after=0)

s = new_slide(EB4, "4.4 Trục không gian: m_sys (Eq. 2)",
              "• m_sys: khối lượng chú ý của head lên token system, trung bình trên Q\n• Đo mức head dựa vào prior của system prompt")
formula(s, "f_msys", 0.89, 2.2, 11.5, scale=1.55, align="center")
add_card(s, 0.89, 3.9, 11.56, 2.4, STRIP)
add_text(s, 1.14, 4.05, 11.1, 2.1, ["m_sys: khối lượng chú ý của head (l, h) lên các token system, trung bình trên tập truy vấn Q", "Cao khi head dựa nhiều vào prior của system prompt"], size=19, color=NAVY, bullet=True, after=10)

fig_slide(EB4, "4.5 Độ tin cậy vào system prompt (Figure 13)", figpath(13), "Figure 13: ROC của độ tin cậy vào system prompt, tail=32 và tail=1",
          "Hình 13 của paper (Appendix A.3)", ["(a) tail = 32: ROC AUC = 0,7626", "(b) tail = 1: ROC AUC = 0,8226", "Độ tin cậy vào system prompt tách mẫu ảo giác khỏi mẫu đúng"],
          "• Fig 13: ROC của system reliance (tất cả head gộp) với hai cửa sổ\n• AUC 0,7626 (tail=32) và 0,8226 (tail=1)", fw=7.9)

s = new_slide(EB4, "4.6 Bất định thị giác: H_vis (Eq. 3)",
              "• Chuẩn hoá chú ý riêng trên token ảnh, rồi lấy entropy\n• H_vis cao: head phân tán, không bám bằng chứng thị giác")
y = 1.95
for name, note in (("f_ahat", "chú ý chuẩn hoá riêng trên token ảnh"), ("f_hvis", "entropy trung bình trên Q: càng cao, head càng phân tán")):
    add_text(s, 0.89, y, 11.5, 0.4, [note], size=17, color=GREY, after=0)
    y += 0.45 + formula(s, name, 0.89, y + 0.45, 11.0, scale=1.5, align="center") + 0.3
add_card(s, 0.89, 5.5, 11.56, 0.9, STRIP)
add_text(s, 1.14, 5.58, 11.1, 0.75, ["Head rủi ro: prior hoạt động mạnh và độ tin cậy thị giác sụp (H_vis cao)"], size=19, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, after=0)

s = new_slide(EB4, "4.7 Điểm rủi ro kết hợp S (Eq. 4)",
              "• S = m_sys · H_vis: bộ lọc hội (conjunctive)\n• Giữ top-k head mỗi layer; k = 0,45 với LLaVA-1.5\n• Layer sớm đến giữa")
formula(s, "f_S", 0.89, 2.1, 11.5, scale=1.7, align="center")
add_card(s, 0.89, 3.6, 11.56, 2.8, STRIP)
add_text(s, 1.14, 3.75, 11.1, 2.6, ["Tích của hai đại lượng: chỉ head vừa dựa vào system vừa mất bám thị giác mới có S cao", "Giữ top-k head theo S ở mỗi layer; k = 0,45 với LLaVA-1.5",
                                     "Chỉ các layer sớm đến giữa: paper nêu 2–13, code phát hành dùng 2–15"], size=19, color=NAVY, bullet=True, after=10)

fig_slide(EB4, "4.8 S có chẩn đoán được ảo giác? (Figure 3a)", panel("fig_03a"), "Figure 3a: đường ROC của điểm rủi ro chung S",
          "Hình 3(a) của paper", ["ROC của điểm rủi ro chung S", "AUC ≈ 0,818 (theo chú thích hình)"],
          "• Fig 3a: ROC của S trên mẫu đúng và mẫu ảo giác\n• AUC ≈ 0,818", fw=7.4)
fig_slide(EB4, "4.9 Phân bố điểm S (Figure 3b)", panel("fig_03b"), "Figure 3b: phân bố điểm rủi ro chung S",
          "Hình 3(b) của paper", ["Mẫu ảo giác (cam) dịch về phía S cao", "Mẫu đúng (xanh) tập trung ở S thấp hơn"],
          "• Fig 3b: histogram của S, Faithful và Hallucinated\n• Phân bố ảo giác dịch về S cao", fw=7.4)

s = new_slide(EB4, "4.10 Insight II: bão hoà logit (Eq. 5)",
              "• L̃ = Π_dtype(L − γ) cho head thuộc H_R; head khác giữ nguyên\n• Ã = Softmax(L̃)\n• γ ≈ 10⁴; Softmax bất biến theo phép dịch trong số học chính xác, hiệu ứng dựa trên độ chính xác số dtype")
y = 1.95
for name in ("f_inter", "f_Atilde"):
    y += formula(s, name, 0.89, y, 11.0, scale=1.45, align="center") + 0.3
add_card(s, 0.89, 4.5, 11.56, 1.9, STRIP)
add_text(s, 1.14, 4.62, 11.1, 1.7, ["Trừ hằng số lớn γ khỏi logit của các head rủi ro rồi chiếu về dtype của mô hình", "Mục tiêu: triệt đường tắt, giữ neo cấu trúc (khác với cắt tỉa hoặc che)"], size=19, color=NAVY, bullet=True, after=10)

fig_slide(EB4, "4.11 Tác động lên một head (Figure 15)", panel("fig_15a"), "Figure 15a: head rủi ro trước và sau can thiệp, Layer 2 Head 23",
          "Hình 15(a) của paper (Appendix A.4): Layer 2, Head 23", ["Trái: baseline; phải: sau can thiệp", "Độ tin cậy vào system giảm từ 84,05% xuống 7,39%", "Bản đồ chú ý thị giác: entropy 4,36 → 2,76"],
          "• Fig 15a: ví dụ một head rủi ro\n• System reliance 84,05% (baseline) → 7,39% (can thiệp)\n• Visual attention entropy H = 4,36 → 2,76", fw=9.0)

s = new_slide(EB4, "4.12 RQ3: tập ứng viên và tín hiệu xung đột (Eq. 6)",
              "• V_t: token có xác suất P_obs > β · max P_obs\n• d_t = JSD(P_obs ‖ P_do) trên V_t")
y = 1.95
for name, note in (("f_Vt", "tập ứng viên đã cắt đuôi theo ngưỡng β"), ("f_dt", "độ xung đột giữa hai nhánh: phân kỳ Jensen–Shannon")):
    add_text(s, 0.89, y, 11.5, 0.4, [note], size=17, color=GREY, after=0)
    y += 0.45 + formula(s, name, 0.89, y + 0.45, 11.0, scale=1.45, align="center") + 0.3

s = new_slide(EB4, "4.13 Cổng hợp nhất (Eq. 7)",
              "• λ_t = α nếu d_t < τ_JS, ngược lại λ_t = d_t\n• z_final = z_obs + λ_t · z_do\n• Mặc định α = 2, β = 0,1, τ_JS = 0,2")
y = 1.95
for name in ("f_lambda", "f_zfinal", "f_gate"):
    y += formula(s, name, 0.89, y, 11.0, scale=1.4, align="center") + 0.3
add_card(s, 0.89, 5.7, 11.56, 0.7, STRIP)
add_text(s, 1.14, 5.74, 11.1, 0.62, [[("Mặc định: ", {"bold": True}), ("α = 2 · β = 0,1 · τ_JS = 0,2 · γ ≈ 10⁴ · k = 0,45 (LLaVA-1.5)", {})]], size=17, anchor=MSO_ANCHOR.MIDDLE, after=0)

fig_slide(EB4, "4.14 Tóm tắt thuật toán (Figure 4)", figpath(4), "Figure 4: Fox gồm chẩn đoán, can thiệp và hợp nhất",
          "Hình 4 của paper", None,
          "• Chẩn đoán (S) → can thiệp logit (L̃) → hợp nhất (λ_t)\n• Hai nhánh P_obs, P_do: chi phí khoảng 2 lần suy luận (paper 1,87×)", fw=11.56)

# 5 --------------------------------------------------------------------------
s = new_slide(EB5, "5.1 Thiết lập thí nghiệm",
              "• Backbone: LLaVA-1.5, InstructBLIP, Shikra; Qwen3-VL-8B, InternVL3-8B ở Table 10\n• Baseline: VCD, ICD, OPERA, SID, CausalMM, cộng Sampling\n• Benchmark: POPE, CHAIR, MME, MMBench, MathVista, GPT-4V\n• Nucleus sampling p = 0,9, T = 1,0 (OPERA: beam search); paper chạy trên A100")
rows = [["", "Nội dung"],
        ["Backbone", "LLaVA-1.5 · InstructBLIP · Shikra (Qwen3-VL-8B, InternVL3-8B ở Table 10)"],
        ["Baseline", "Sampling · VCD · ICD · OPERA · CausalMM · SID"],
        ["Benchmark", "POPE · CHAIR · MME · MMBench · MathVista · GPT-4V"],
        ["Giải mã", "Nucleus sampling p = 0,9, T = 1,0 (OPERA: beam search)"],
        ["Siêu tham số", "α = 2 · β = 0,1 · (k, τ_JS) = (0,45; 0,2) cho LLaVA-1.5"]]
add_table(s, 0.89, 2.0, 11.56, [2.2, 9.36], rows, size=17, row_h=0.7, name="Thiết lập")

s = new_slide(EB5, "5.2 Độ đo: POPE và CHAIR",
              "• POPE: (I, q_o) → Yes/No; Acc, F1\n• CHAIR_S = tỉ lệ caption có vật thể bịa\n• CHAIR_I = tỉ lệ vật thể bịa trên vật thể được nêu\n• CHAIR thấp hơn là tốt hơn")
add_text(s, 0.89, 1.95, 5.6, 0.4, ["POPE: có/không"], size=20, bold=True, color=BLUE, after=0)
y = 2.5
for name in ("f_pope_io", "f_pope_q", "f_pope_acc"):
    y += formula(s, name, 0.89, y, 5.7, scale=1.2) + 0.4
add_text(s, 6.95, 1.95, 5.5, 0.4, ["CHAIR: caption"], size=20, bold=True, color=BLUE, after=0)
y = 2.5
for name in ("f_chair_s", "f_chair_i"):
    y += formula(s, name, 6.95, y, 5.5, scale=1.0) + 0.5
add_text(s, 6.95, y + 0.1, 5.5, 1.2, ["500 ảnh COCO val2014; vật thể được so với nhãn của ảnh."], size=15, color=INK, after=0)

s = new_slide(EB5, "5.3 POPE trên LLaVA-1.5 (Table 1)",
              "• Table 1, phần LLaVA-1.5: accuracy theo ba split\n• Fox: 89,33 / 86,70 / 81,93 (paper)\n• Ours: trung bình các seed hiện có; hàng VCD, ICD, CausalMM, SID do nhóm tự cài hoặc chạy lại")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T1[P.LLAVA][m][i], D1["table1"][P.LLAVA][m][i]) for i in range(3)]) for m in P.METHODS]
pe_table(s, ["Random", "Popular", "Adversarial"], rows, 1.0, first_w=2.0, name="Table 1 LLaVA-1.5")
add_text(s, 0.89, 6.1, 11.56, 0.8, [[("Fox − Sampling (Adversarial): ", {"bold": True}), ("paper +5,16 · Ours +5,03 [+4,68; +5,38], 10 seed. ", {}), (LEG, {"color": GREY, "size": 13})]], size=16, after=0)

s = new_slide(EB5, "5.4 CHAIR trên LLaVA-1.5 (Table 2)",
              "• Table 2, phần LLaVA-1.5: CHAIR_S và CHAIR_I\n• Fox: 46,40 và 12,90 (paper)\n• Tập 500 ảnh COCO của paper không nêu tên; năm lần rút ảnh cho CHAIR_S dịch 5,20 điểm")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T2[P.LLAVA][m][i], D1["table2"][P.LLAVA][m][i]) for i in range(2)]) for m in P.METHODS]
pe_table(s, ["CHAIR_S", "CHAIR_I"], rows, 2.0, first_w=2.4, name="Table 2 LLaVA-1.5")
add_text(s, 0.89, 6.1, 11.56, 0.8, [[("Fox − Sampling (CHAIR_S): ", {"bold": True}), ("paper −11,20 · Ours −6,98 [−9,25; −4,71]. ", {}), ("Tập 500 ảnh của paper không nêu tên (CHAIR_S dịch 5,20 điểm giữa các lần rút ảnh).", {"color": GREY, "size": 13})]], size=16, after=0)

fig_slide(EB5, "5.5 MME (Figure 5)", figpath(5), "Figure 5: điểm MME theo tập con trên LLaVA-1.5 và InstructBLIP",
          "Hình 5 của paper: MME trên LLaVA-1.5 và InstructBLIP", ["Điểm theo tập con: Existence, Count, Position, Color, Total", "So Sampling, VCD, ICD, SID, Fox", "Fox được báo là tăng tổng điểm trên mọi backbone"],
          "• Fig 5: MME theo tập con, hai backbone\n• Ours: bộ chấm MME tự viết", ours="fox off − Fox = +58,4 điểm (10 seed; khoảng 90%: +44,9 đến +71,9).")

fig_slide(EB5, "5.6 Ablation: vùng layer (Figure 7)", figpath(7), "Figure 7: độ mạnh chẩn đoán của H_vis theo layer, khung đỏ là vùng can thiệp",
          "Hình 7 của paper", ["|AUC − 0,5| của H_vis theo layer (max và mean)", "Khung đỏ: vùng can thiệp mặc định, layer sớm đến giữa"],
          "• Fig 7: |AUC − 0,5| mỗi layer\n• Vùng can thiệp: layer 2–13")

fig_slide(EB5, "5.7 Ablation: chọn head (Figure 8)", figpath(8), "Figure 8: hiệu của head chẩn đoán trừ head ngẫu nhiên theo K",
          "Hình 8 của paper", ["Δ Mean F1 và Δ Mean Acc theo K", "Head chẩn đoán hơn head ngẫu nhiên ở mọi K (chênh 0,36 đến 1,16 Mean Acc)"],
          "• Fig 8: (Ours − Random) theo K\n• Chọn head theo chẩn đoán tốt hơn ngẫu nhiên", ours="head ngẫu nhiên +4,54 so với +5,03 của Fox (POPE-Adversarial, LLaVA-1.5).")

s = new_slide(EB5, "5.8 Ablation: vị trí truy vấn (Table 12)",
              "• Table 12 (cùng số liệu với Table 4): vị trí truy vấn Q\n• x_last + y_(t−1) cho Acc 85,99 và CHAIR_S 46,40\n• Ours: POPE-adversarial, 3 seed; hàng y_(t−1) only chưa chạy")
names = {"random": "Random token", "mean_all": "Mean-pool (all tokens)", "x_last": "x_last only", "y_prev": "y_(t−1) only", "both": "x_last + y_(t−1) (Fox)"}
rows = [(names[a], [(P.T12[a][i], D2["table12"][a][i]) for i in range(4)]) for a in P.T12]
pe_table(s, ["Acc", "F1", "CHAIR_S", "CHAIR_I"], rows, 1.5, first_w=3.0, name="Table 12")
add_text(s, 0.89, 5.6, 11.56, 0.7, [LEG], size=13, color=GREY, after=0)

s = new_slide(EB5, "5.9 Ablation: chiến lược hợp nhất (Table 14)",
              "• Table 14: fixed (λ = α), dynamic (λ = d_t), hybrid (Eq. 7)\n• Paper: hybrid cho CHAIR_S 46,40, CHAIR_I 12,90\n• Ours: F1 mức đối tượng của CHAIR")
nm = {"fixed": "Always fixed (λ = α)", "dynamic": "Always dynamic (λ = d_t)", "hybrid": "Hybrid, Eq. (7)"}
rows = [(nm[f], [(P.T14[f][i], D2["table14"][f][i]) for i in range(3)]) for f in P.T14]
pe_table(s, ["CHAIR_S", "CHAIR_I", "F1"], rows, 1.5, first_w=3.4, name="Table 14")
add_text(s, 0.89, 4.3, 11.56, 0.7, [LEG], size=13, color=GREY, after=0)

fig_slide(EB5, "5.10 Vai trò của cổng JSD (Figure 19)", figpath(19), "Figure 19: giải mã không có cổng JSD mất thông tin ngữ cảnh",
          "Hình 19 của paper (Appendix)", ["Không có cổng JSD: caption mất thông tin ngữ cảnh", "Có cổng (Fox): caption đúng"],
          "• Fig 19: so sánh caption LLaVA-1.5, decoding without JSD, Fox\n• Gate bảo toàn ngữ cảnh", ours="số ở slide Table 14 phía trước.", fw=7.0)

fig_slide(EB5, "5.11 Độ nhạy siêu tham số (Figure 9)", figpath(9), "Figure 9: CHAIR_S, CHAIR_I và F1 theo k, τ_JS và β trên LLaVA-1.5",
          "Hình 9 của paper: đường nét đứt là Sampling; InstructBLIP và Shikra ở phụ lục", None,
          "• Fig 9: ba lần quét k, τ_JS, β\n• Fig 16, 17: InstructBLIP và Shikra", fw=11.56)

s = new_slide(EB5, "5.12 Độ nhạy của α (Table 7)",
              "• Table 7: α từ 0 đến 3; Mean Acc tăng mạnh từ α = 0 lên 1 rồi bão hoà\n• Paper: trung bình ba split; Ours: adversarial, giải mã tham lam")
rows = [(f"α = {a}", [(P.T7[a][i], D2["table7"][a][i]) for i in range(2)]) for a in P.T7]
pe_table(s, ["Mean Acc", "Mean F1"], rows, 1.0, first_w=3.0, name="Table 7")
add_text(s, 0.89, 4.5, 11.56, 0.9, ["Paper: trung bình ba split. Ours: chỉ POPE-adversarial, giải mã tham lam, một seed. " + LEG], size=13, color=GREY, after=0)

s = new_slide(EB5, "5.13 Backbone mới (Table 10)",
              "• Table 10 (Table 3 là bản trích): Qwen3-VL-8B và InternVL3-8B\n• POPE-Adversarial Acc, F1; CHAIR_S, CHAIR_I\n• Hàng “+ một từ”: câu lệnh trả lời một từ, không có trong paper")
rows = []
for bb in ("Qwen3-VL-8B", "InternVL3-8B"):
    for m in ("sampling", "fox"):
        rows.append((f"{bb} · {'Sampling' if m == 'sampling' else 'Fox'}", [(P.T10[bb][m][i], D2["table10"][bb][m][i]) for i in range(4)]))
        if bb == "Qwen3-VL-8B":
            rows.append((f"{bb} · {'Sampling' if m == 'sampling' else 'Fox'} + một từ", [(None, D2["table10"][bb][f"{m}_oneword"][i]) for i in range(4)]))
pe_table(s, ["POPE Acc", "POPE F1", "CHAIR_S", "CHAIR_I"], rows, 1.5, first_w=3.6, size=14, row_h=0.4, name="Table 10")
add_text(s, 0.89, 5.2, 11.56, 1.2, [LEG + " VCD, SID ở backbone mới: Ours chưa có."], size=13, color=GREY, after=0)

s = new_slide(EB5, "5.14 Độ trễ (Table 6)",
              "• Table 6: độ trễ trên LLaVA-1.5\n• Paper: Fox 1,87× Sampling; đo trên 8 A100\n• Ours: 2×T4 nên mức tuyệt đối khác; chỉ so được tỉ lệ")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T6[m][0], D2["table6"][m][0]), (P.T6[m][1], D2["table6"][m][1]), (P.T6[m][2], D2["table6"][m][2])]) for m in P.T6]
pe_table(s, ["1/token (ms)", "10/token (ms)", "ACC (%)"], rows, 20.0, first_w=2.6, name="Table 6")
add_text(s, 0.89, 5.0, 11.56, 1.3, ["Paper: 8×A100 · Ours: 2×T4: chỉ so được tỉ lệ Fox/Sampling (paper 1,87×; Ours 2,03×). " + LEG], size=13, color=GREY, after=0)

fig_slide(EB5, "5.15 Ví dụ định tính: mô tả ảnh (Figure 10)", figpath(10), "Figure 10: mô tả ảnh của LLaVA, VCD và Fox",
          "Hình 10 của paper (chữ đỏ: ảo giác)", None,
          "• Fig 10: caption LLaVA, VCD, Fox cho cùng một ảnh\n• Chữ đỏ: ảo giác; Fox đúng", fw=11.56)
fig_slide(EB5, "5.16 Ví dụ định tính: POPE (Figure 11)", figpath(11), "Figure 11: ví dụ POPE, LLaVA, InstructBLIP, Shikra và Fox",
          "Hình 11 của paper", ["LLaVA, InstructBLIP, Shikra trả lời “Yes” cho vật thể không tồn tại", "Fox trả lời “No”"],
          "• Fig 11: ví dụ POPE trên ba backbone\n• Baseline chịu thiên lệch tồn tại; Fox sửa", fw=6.0)

# 6 --------------------------------------------------------------------------
s = new_slide(EB6, "6 Kết luận",
              "• Chẩn đoán head rủi ro bằng S = m_sys · H_vis\n• Can thiệp logit bằng bão hoà, không huấn luyện lại\n• Hợp nhất hai nhánh bằng cổng JSD\n• Kết quả trên POPE, CHAIR, MME")
items = (("Chẩn đoán", "Đường tắt từ system prompt qua các head rủi ro; điểm S = m_sys · H_vis"),
         ("Can thiệp", "Bão hoà logit attention ở các head rủi ro: L̃ = Π_dtype(L − γ); không huấn luyện lại"),
         ("Hợp nhất", "Hai nhánh P_obs và P_do hoà giải bằng cổng JSD: z_final = z_obs + λ_t · z_do"),
         ("Kết quả", "POPE, CHAIR, MME trên LLaVA-1.5, InstructBLIP, Shikra; so với VCD, ICD, SID, OPERA"))
for k, (head, body) in enumerate(items):
    y = 1.95 + k * 1.2
    add_card(s, 0.89, y, 11.56, 1.05)
    add_badge(s, 1.1, y + 0.27, str(k + 1))
    add_text(s, 1.85, y + 0.08, 10.3, 0.4, [head], size=22, bold=True, after=0)
    add_text(s, 1.85, y + 0.52, 10.3, 0.5, [body], size=17, color=INK, after=0)

# --------------------------------------------------------------------------- #
# references
# --------------------------------------------------------------------------- #
s = new_slide("", "Tài liệu tham khảo", "Danh sách tài liệu chính của bài trình bày.")
for shp in s.shapes:
    if shp.name == "TextBox 2":
        shp._element.getparent().remove(shp._element)
        break
refs = ["[1] Liu Yu et al., Dismantling Pathological Shortcuts: A Causal Framework for Faithful LVLM Decoding. ICML 2026 (PMLR v306)",
        "[2] Li et al., Evaluating Object Hallucination in Large Vision-Language Models (POPE). arXiv:2305.10355, 2023",
        "[3] Rohrbach et al., Object Hallucination in Image Captioning (CHAIR). arXiv:1809.02156, 2018",
        "[4] Liu et al., Improved Baselines with Visual Instruction Tuning (LLaVA-1.5). CVPR 2024",
        "[5] Leng et al., Mitigating Object Hallucinations in LVLMs through Visual Contrastive Decoding (VCD). CVPR 2024",
        "[6] Huang et al., OPERA: Alleviating Hallucination in MLLMs via Over-Trust Penalty and Retrospection-Allocation. CVPR 2024",
        "[7] Huo et al., Self-Introspective Decoding: Alleviating Hallucinations for LVLMs (SID). ICLR 2025",
        "[8] Fu et al., MME: A Comprehensive Evaluation Benchmark for MLLMs. arXiv:2306.13394, 2023",
        "[9] Liu et al., MMBench: Is Your Multi-modal Model an All-around Player? arXiv:2307.06281, 2023",
        "[10] Lu et al., MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts. ICLR 2024",
        "[11] Bai et al., Qwen3-VL Technical Report. arXiv:2511.21631, 2025",
        "[12] Zhu et al., InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source MLLMs. arXiv:2504.10479, 2025"]
add_text(s, 0.89, 2.0, 11.56, 4.8, refs, size=14, color=NAVY, after=6)

# --------------------------------------------------------------------------- #
# appendix
# --------------------------------------------------------------------------- #
REF_NEW = len(prs.slides) - N_ORIG
page_no[0] += 1                    # the closing slide takes this slot, so appendix page numbers match slide positions
APPX_EB = "PHỤ LỤC"
k = [0]


def appx_fig(n, title, descr):
    k[0] += 1
    fig_slide(APPX_EB, f"Phụ lục A.{k[0]}  Hình {n}: {title}", figpath(n), descr, f"Hình {n} của paper: {title}", None, f"• Fig {n}: {title}", fw=11.56)


appx_fig(6, "đánh giá GPT-4V trên ba backbone", "ACC và Detail của Baseline, VCD, SID, OPERA, Fox")
appx_fig(14, "độ thưa của điểm rủi ro chung", "PR, ΔAUC của 32 head đầu, ROC AUC theo top-K")
appx_fig(16, "độ nhạy tham số trên InstructBLIP", "CHAIR_S, CHAIR_I, F1 theo k, τ_JS, β")
appx_fig(17, "độ nhạy tham số trên Shikra", "CHAIR_S, CHAIR_I, F1 theo k, τ_JS, β")
appx_fig(18, "MME trên Shikra", "điểm theo tập con trên Shikra")
appx_fig(20, "ví dụ định tính trên LLaVA-1.5", "LLaVA-1.5 (Sampling) và Fox")
appx_fig(21, "ví dụ định tính trên InstructBLIP", "InstructBLIP (Sampling) và Fox")
appx_fig(22, "ví dụ định tính trên Shikra", "Shikra (Sampling) và Fox")


def appx_pope(bb, label):
    k[0] += 1
    s = new_slide(APPX_EB, f"Phụ lục A.{k[0]}  Table 1: POPE trên {label}", f"• Table 1, phần {label}: accuracy theo ba split")
    rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T1[bb][m][i], D1["table1"][bb][m][i]) for i in range(3)]) for m in P.METHODS]
    pe_table(s, ["Random", "Popular", "Adversarial"], rows, 1.0, first_w=2.0, name=f"Table 1 {label}")
    add_text(s, 0.89, 6.1, 11.56, 0.6, [LEG], size=13, color=GREY, after=0)


def appx_chair(bb, label):
    k[0] += 1
    s = new_slide(APPX_EB, f"Phụ lục A.{k[0]}  Table 2: CHAIR trên {label}", f"• Table 2, phần {label}: CHAIR_S và CHAIR_I")
    rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T2[bb][m][i], D1["table2"][bb][m][i]) for i in range(2)]) for m in P.METHODS]
    pe_table(s, ["CHAIR_S", "CHAIR_I"], rows, 2.0, first_w=2.4, name=f"Table 2 {label}")
    add_text(s, 0.89, 6.1, 11.56, 0.6, [LEG], size=13, color=GREY, after=0)


appx_pope(P.IBLIP, "InstructBLIP")
appx_pope(P.SHIKRA, "Shikra")
appx_chair(P.IBLIP, "InstructBLIP")
appx_chair(P.SHIKRA, "Shikra")

k[0] += 1
s = new_slide(APPX_EB, f"Phụ lục A.{k[0]}  Table 11: MMBench và MathVista", "• Table 11: MMBench (overall, reasoning, perception) và MathVista")
rows = []
for m in ("sampling", "vcd", "fox"):
    rows.append((f"MMBench · {P.LABEL[m] if m != 'fox' else 'Fox'}", [(P.T11_MMB[m][i], D2["table11"]["mmbench"][m][i]) for i in range(3)]))
for kk, v in P.T11_MV.items():
    rows.append((f"MathVista · {kk}", [(v, D2["table11"]["mathvista"][kk]), (None, None), (None, None)]))
pe_table(s, ["Overall / Acc", "Reasoning", "Perception"], rows, 2.0, first_w=3.6, size=14, row_h=0.4, name="Table 11")
add_text(s, 0.89, 5.6, 11.56, 0.7, [LEG], size=13, color=GREY, after=0)

k[0] += 1
s = new_slide(APPX_EB, f"Phụ lục A.{k[0]}  Table 15: cửa sổ layer thủ công và tự động", "• Table 15: Acc POPE-adversarial, cửa sổ thủ công và tự động")
rows = [["Model", "Thủ công", "Paper", "Ours", "Tự động", "Paper", "Ours"]]
for mdl, (mw, ma, aw, aa) in P.T15.items():
    o = D2["table15"][mdl]
    ov0 = o[0][0] if o[0] else None
    ov1 = o[1][0] if o[1] else None
    rows.append([mdl, mw, (fmt(ma), {"color": GREY, "bold": False}), (fmt(ov0), {"bold": True, "fill": tint(ma, ov0, 1.0) or "FFFFFF"}),
                 aw, (fmt(aa), {"color": GREY, "bold": False}), (fmt(ov1), {"bold": True, "fill": tint(aa, ov1, 1.0) or "FFFFFF"})])
add_table(s, 0.89, 2.0, 11.56, [2.6, 1.5, 1.4, 1.4, 1.5, 1.4, 1.4], rows, size=15, row_h=0.55, name="Table 15")
add_text(s, 0.89, 5.6, 11.56, 0.7, [LEG], size=13, color=GREY, after=0)

# --------------------------------------------------------------------------- #
# closing slide
# --------------------------------------------------------------------------- #
for shp in SRC["thanks"].shapes:
    if shp.name == "Footer":
        shp.text_frame.paragraphs[1].runs[0].text = "CS2229 · Fox: Dismantling Pathological Shortcuts (ICML 2026)"

# --------------------------------------------------------------------------- #
# table of contents
# --------------------------------------------------------------------------- #
toc = SRC["toc"]
for shp in list(toc.shapes):
    if shp.name.startswith("TextBox"):
        shp._element.getparent().remove(shp._element)
    elif shp.name == "Text 44":
        shp.text_frame.paragraphs[0].runs[0].text = "CS2229 · Fox"
for col, items in ((0.89, SECTIONS[:4]), (7.1, SECTIONS[4:])):
    y = 1.98
    for head, subs in items:
        pg = pages(subs[0][1]) if len(subs) == 1 and not subs[0][0] else ""
        add_text(toc, col, y, 4.7, 0.36, [head], size=22, bold=True, after=0)
        if pg:
            add_text(toc, col + 4.25, y, 1.3, 0.36, [pg], size=18, color=INK, align=PP_ALIGN.RIGHT, after=0)
        y += 0.40
        for sub, pgn in subs:
            if not sub:
                continue
            add_text(toc, col + 0.4, y, 4.1, 0.34, [sub], size=16, color=INK, after=0)
            add_text(toc, col + 4.25, y, 1.3, 0.34, [pages(pgn)], size=16, color=INK, align=PP_ALIGN.RIGHT, after=0)
            y += 0.31
        y += 0.12
toc.notes_slide.notes_text_frame.text = "• Bối cảnh và bài toán • Phương pháp (Eq. 1–7) • Thiết lập thí nghiệm • Kết quả (có cột Ours) • Ablation • Kết luận"

# --------------------------------------------------------------------------- #
# drop the template's content slides, keep cover, toc, closing; closing goes last
# --------------------------------------------------------------------------- #
lst = prs.slides._sldIdLst
ids = list(lst)
for i in range(N_ORIG - 1, 1, -1):
    if i == THANKS_IDX:
        continue
    prs.part.drop_rel(ids[i].rId)
    lst.remove(ids[i])
closing = ids[THANKS_IDX]
lst.remove(closing)
lst.insert(2 + REF_NEW, closing)     # right after the references; the appendix follows
# papers/ is git-ignored: this deck embeds the paper's own figures
out = os.path.join(REPO, "papers", "CS2229_figures_raw.pptx")
prs.save(out)
print("saved", out, "slides:", len(prs.slides))
