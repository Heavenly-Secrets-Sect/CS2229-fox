#!/usr/bin/env python3
"""Draft of the CS2229 presentation on the CS2203 template (python-pptx).

Run: PYTHONPATH=src python3 slides/build_cs2229_deck.py   (TEMPLATE=<path> to use another template).
The raw output still holds the template's unused media; slides/CS2229_draft.pptx is that file after the
pptx skill's clean.py. Cover: course CS2229 (Thuật toán và lý thuyết máy học), TS. Lương Ngọc Hoàng, Nguyễn Tuấn Kiệt (26848106), Phan Hoàng Tuấn (26848249).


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
        add_text(s, x + 0.2, 2.1, w - 0.4, 4.2, bullets, size=18, color=NAVY, bullet=True, after=10)
        if ours:
            add_text(s, x + 0.2, 5.4, w - 0.4, 1.0, [[("Ours: ", {"bold": True, "color": BLUE}), (ours, {})]], size=15, color=NAVY, after=0)
    return s


def pe_table(s, groups, rows, tol, y=1.95, first_w=2.6, size=15, row_h=0.42, name=None, x=0.89, w=11.56):
    """Paper | Ours pair of columns per group. rows: (label, [(paper, (ours, n) | None) ...])."""
    n = len(groups)
    rr = [[""] + [g if k == 0 else "" for g in groups for k in (0, 1)], [""] + ["Paper", "Ours"] * n]
    for label, pairs in rows:
        row = [label]
        for pv, o in pairs:
            ov = o[0] if isinstance(o, tuple) else o
            row += [(fmt(pv), {"color": GREY, "bold": False}), (fmt(ov), {"bold": True, "fill": tint(pv, ov, tol) or "FFFFFF"})]
        rr.append(row)
    cw = [first_w] + [(w - first_w) / (2 * n)] * (2 * n)
    tbl = add_table(s, x, y, w, cw, rr, header_rows=2, size=size, row_h=row_h, name=name)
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
MAIN_SLIDES = []    # (title, page) of the numbered main slides, for the detailed table of contents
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
    key = "A" if eyebrow.startswith("PHỤ LỤC") else (m.group(1) if m else ("ref" if title.startswith("Tài liệu") else None))
    if key:
        PAGES.setdefault(key, []).append(page_no[0])
    if m and not eyebrow.startswith("PHỤ LỤC"):
        MAIN_SLIDES.append((title, page_no[0]))
    return s


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
D1 = P.build()
D2 = P.build2()
SECTION_NAMES = {"1": "1  Bối cảnh", "2": "2  Cơ sở lý thuyết", "3": "3  Phương pháp Fox", "4": "4  Thực nghiệm", "5": "5  Kết luận"}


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
                        r.text = r.text.replace(OLD_BAND, "CS2229 · Thuật toán và lý thuyết máy học").replace("CS2203", "CS2229")

# --------------------------------------------------------------------------- #
# cover
# --------------------------------------------------------------------------- #
cov = SRC["cover"]
for shp in cov.shapes:
    if shp.name == "Course":
        shp.text_frame.paragraphs[0].runs[0].text = "ĐỒ ÁN MÔN HỌC  ·  CS2229 – THUẬT TOÁN VÀ LÝ THUYẾT MÁY HỌC"
    elif shp.name == "Title":
        shp.text_frame.paragraphs[0].runs[0].text = "FOX: DISMANTLING PATHOLOGICAL SHORTCUTS"
        shp.text_frame.paragraphs[1].runs[0].text = "GIẢM ẢO GIÁC CHO LVLM  ·  ICML 2026"
    elif shp.name == "Team":
        ps = shp.text_frame.paragraphs
        ps[0].runs[1].text = "TS. Lương Ngọc Hoàng"
        ps[1].runs[1].text = "Nguyễn Tuấn Kiệt  ·  MSHV 26848106"
        ps[2].runs[0].text = "\t\t\tPhan Hoàng Tuấn  ·  MSHV 26848249"
cov.notes_slide.notes_text_frame.text = "Fox (ICML 2026): khung nhân quả giảm ảo giác đối tượng cho LVLM, không huấn luyện lại."

# --------------------------------------------------------------------------- #
# paper flow: plain-language slides (what the figure or formula means), titles without figure/table numbers
# --------------------------------------------------------------------------- #
EB1, EBT, EB3, EB4, EB5 = "1 · BỐI CẢNH", "2 · CƠ SỞ LÝ THUYẾT", "3 · PHƯƠNG PHÁP FOX", "4 · THỰC NGHIỆM", "5 · KẾT LUẬN"


def lefty(rows):
    """Left-align the text columns of a table given as lists of str (header row untouched)."""
    return [rows[0]] + [[r[0]] + [(c, {"align": PP_ALIGN.LEFT, "bold": False}) for c in r[1:]] for r in rows[1:]]


def text_card(s, x, y, w, h, items, size=18, title=None):
    """A shaded card with short bullets: what the audience should take from the slide."""
    add_card(s, x, y, w, h, STRIP)
    yy = y + 0.12
    if title:
        add_text(s, x + 0.2, yy, w - 0.4, 0.4, [title], size=size + 2, bold=True, color=BLUE, after=0)
        yy += 0.5
    add_text(s, x + 0.2, yy, w - 0.4, h - (yy - y) - 0.1, items, size=size, color=NAVY, bullet=True, after=8)


# 1.1 ------------------------------------------------------------------------
s = new_slide(EB1, "1.1 Ảo giác và giả định phổ biến",
              "Mở bài: LVLM giỏi suy luận nhưng hay nêu vật thể không có trong ảnh. Nói vì sao quan trọng (y tế, AI hiện thân), rồi hai hướng giảm ảo giác, và giả định chung mà paper sẽ phản bác.")
formula(s, "f_hallu", 0.89, 1.85, 11.5, scale=1.3, align="center")
text_card(s, 0.89, 3.0, 11.56, 3.7, [
    "Ảo giác đối tượng (object hallucination): LVLM mô tả hoặc trả lời nêu vật thể không có trong ảnh",
    "Hậu quả nặng ở lĩnh vực an toàn cao (ảnh y khoa, AI hiện thân): một token sai cũng có thể gây sai lầm lớn",
    "Hai hướng giảm ảo giác: alignment lúc training (tốn kém) và can thiệp lúc inference (không huấn luyện lại)",
    "Hầu hết dựa trên một giả định chung, attention intensity assumption: ảo giác là do chú ý thị giác quá ít, nên cách sửa là khuếch đại chú ý vào ảnh (PAI) hoặc triệt prior ngôn ngữ (VCD)"], size=18)

# 1.2 ------------------------------------------------------------------------
fig_slide(EB1, "1.2 Cường độ chú ý và ảo giác", panel("fig_01a"), "m_V,tail của mẫu đúng và mẫu ảo giác",
          "Nguồn: paper, Figure 1(a)", ["m_V,tail: tổng trọng số attention dành cho các token ảnh (chú ý thị giác toàn cục)",
          "So hai nhóm: trả lời đúng (Faithful) và ảo giác (Hallucinated)", "Hai phân bố chồng lên nhau, không khác biệt có ý nghĩa thống kê",
          "Vậy lượng chú ý vào ảnh không phải thứ quyết định ảo giác; cần xem dự đoán được định tuyến đi đâu"],
          "Nói: kiểm tra giả định bằng thí nghiệm có kiểm soát. Paper kiểm tra thêm với hai cửa sổ tính khác nhau (tail=32 và tail=1), kết quả như nhau.", fw=6.6)

# 1.3 ------------------------------------------------------------------------
fig_slide(EB1, "1.3 Đường tắt ở system prompt", panel("fig_01b"), "Xác suất chú ý theo vị trí token tại bước quyết định",
          "Nguồn: paper, Figure 1(b)", ["Đồ thị: xác suất chú ý theo vị trí token tại bước sinh quyết định",
          "Có đỉnh cao ở các token của system prompt: đường tắt bệnh lý",
          "Tăng chú ý thị giác toàn cục (global boost) không làm đỉnh này biến mất",
          "Fox can thiệp có chọn lọc nên giảm được đỉnh, khôi phục bằng chứng thị giác"],
          "Nói: prior ngôn ngữ trong system prompt chi phối đầu ra và bỏ qua bằng chứng thị giác. Đây là đường tắt (pathological shortcut).", fw=7.0)

# 2 · CƠ SỞ LÝ THUYẾT: concepts introduced one by one, with a toy example each ----------------------------

s = new_slide(EBT, "2.1 Token và cách LVLM đọc đầu vào",
              "Khái niệm đầu tiên: token. Ảnh cũng được đổi thành token. Đầu vào gồm system prompt, token ảnh, câu hỏi. Mô hình đọc cả chuỗi rồi sinh từng token trả lời.")
add_pic(s, panel("theory_tokens"), 0.89, 1.85, 11.56, 2.4, "Đầu vào X gồm system prompt, token ảnh và token văn bản, rồi token y_t được sinh ra")
formula(s, "f_input", 0.89, 4.3, 11.56, scale=1.2, align="center")
text_card(s, 0.89, 4.95, 11.56, 2.0, [
    "Token: đơn vị nhỏ nhất mô hình xử lý (một mảnh chữ, hoặc một mảnh ảnh sau khi qua bộ mã hoá thị giác; LLaVA-1.5 dùng 576 token ảnh)",
    "Đầu vào gồm ba phần: chỉ dẫn hệ thống (system prompt, ví dụ “You are a helpful assistant”), ảnh, và câu hỏi cùng lịch sử văn bản",
    "Mô hình đọc cả chuỗi rồi sinh từng token trả lời"], size=16)

s = new_slide(EBT, "2.2 Logit, softmax và sinh token",
              "Logit là điểm thô. Softmax đổi thành xác suất, tổng bằng 1. Sinh tự hồi quy: rút một token theo xác suất, thêm vào chuỗi, lặp lại. Ví dụ ba từ car, bus, truck.")
add_pic(s, panel("theory_softmax"), 0.89, 1.85, 7.3, 3.2, "Logit của ba từ ứng viên và xác suất sau softmax")
formula(s, "f_softmax", 0.89, 5.2, 7.3, scale=1.2, align="center")
formula(s, "f_decode", 0.89, 6.0, 7.3, scale=1.0, align="center")
text_card(s, 8.45, 1.85, 4.0, 5.0, [
    "Logit: điểm thô mô hình gán cho mỗi từ ứng viên",
    "Softmax đổi các điểm thành xác suất, tổng bằng 1",
    "Sinh tự hồi quy: chọn một token theo xác suất, thêm vào chuỗi, rồi lặp lại",
    "Paper dùng nucleus sampling (p = 0,9, T = 1,0): chỉ rút trong nhóm token đầu có tổng xác suất 0,9"], size=16)

s = new_slide(EBT, "2.3 Attention và attention head",
              "Attention: token hiện tại nhìn lại các token trước với trọng số tổng bằng 1. Mỗi layer có nhiều head, mỗi head một kiểu chú ý. Ví dụ: 50% chú ý vào system prompt.")
add_pic(s, panel("theory_attention_row"), 0.89, 1.85, 6.6, 3.4, "Một hàng attention trên sáu token")
formula(s, "f_attention", 0.89, 5.4, 6.6, scale=1.0, align="center")
text_card(s, 7.75, 1.85, 4.7, 5.0, [
    "Mỗi token nhìn lại các token trước nó với trọng số A, tổng bằng 1",
    "Logit L = QKᵀ/√d_k đo độ liên quan, softmax đổi thành A",
    "Mỗi layer có nhiều head, mỗi head chú ý theo kiểu riêng; (l, h) là head h ở layer l",
    "Ví dụ: head này dành 50% chú ý cho system prompt",
    "Fox đọc và sửa chính các trọng số này"], size=16)

s = new_slide(EBT, "2.4 Entropy và JSD",
              "Entropy thấp khi tập trung, cao khi dàn đều. JSD đo hai phân phối khác nhau bao nhiêu. Fox dùng entropy để tìm head không bám ảnh và JSD để đo bất đồng hai nhánh.")
add_pic(s, panel("theory_entropy"), 0.89, 1.85, 7.0, 3.0, "Entropy của chú ý tập trung và chú ý dàn đều")
formula(s, "f_entropy", 0.89, 4.95, 7.0, scale=1.2, align="center")
formula(s, "f_jsd", 0.89, 5.85, 7.0, scale=1.15, align="center")
text_card(s, 8.15, 1.85, 4.3, 5.0, [
    "Entropy đo độ phân tán: thấp khi tập trung vào một chỗ, cao khi dàn đều (tối đa ln N)",
    "Ví dụ 4 token ảnh: (0,7; 0,1; 0,1; 0,1) cho 0,94; dàn đều cho 1,39",
    "JSD đo hai phân phối khác nhau bao nhiêu (đối xứng; M = (P + Q)/2; nhỏ nghĩa là giống nhau)",
    "Fox dùng entropy để tìm head không bám ảnh, JSD để đo độ bất đồng giữa hai nhánh"], size=16)

s = new_slide(EBT, "2.5 Mediator và do-operator",
              "Mediator là biến trung gian. Quan sát chỉ lọc dữ liệu nên dễ lẫn tương quan. do ép biến về một giá trị và xoá các mũi tên đi vào nó, nên đo được ảnh hưởng nhân quả.")
add_pic(s, panel("theory_causal"), 0.89, 1.85, 7.0, 2.6, "Đồ thị nhân quả X → M → Y, trước và sau do(M)")
add_text(s, 0.89, 4.55, 7.0, 0.3, ["Quan sát (see)"], size=15, bold=True, color=BLUE, after=0)
formula(s, "f_see", 0.89, 4.9, 7.0, scale=1.4, align="center")
add_text(s, 0.89, 5.6, 7.0, 0.3, ["Can thiệp (do)"], size=15, bold=True, color=BLUE, after=0)
formula(s, "f_do", 0.89, 5.95, 7.0, scale=1.4, align="center")
text_card(s, 8.15, 1.85, 4.3, 5.0, [
    "Mediator M: biến trung gian, ảnh hưởng của X đi qua M để tới Y",
    "Quan sát: lọc các trường hợp có X = x, dễ lẫn tương quan",
    "Can thiệp do: ép X = x và xoá các mũi tên đi vào X, nên chỉ còn ảnh hưởng nhân quả",
    "Trong Fox: mediator là attention head, do(H_R) cắt đường tắt từ system prompt"], size=16)

s = new_slide(EBT, "2.6 Độ chính xác số và bão hoà logit",
              "Máy tính lưu số với độ chính xác hữu hạn. Toán học: softmax không đổi khi trừ cùng một hằng số. Số học hữu hạn thì khác: Fox dựa vào đó để bão hoà logit (theo paper).")
y = 1.9
for name, lab in (("f_shift", "Toán học (số chính xác)"), ("f_cast", "Số học hữu hạn (fp16)")):
    add_text(s, 0.89, y, 7.5, 0.3, [lab], size=15, bold=True, color=BLUE, after=0)
    y += 0.34 + formula(s, name, 0.89, y + 0.34, 7.5, scale=1.1, align="center") + 0.3
text_card(s, 8.65, 1.85, 3.8, 5.0, [
    "Máy tính lưu số thực với độ chính xác hữu hạn (fp16: khoảng ba chữ số có nghĩa)",
    "Số càng lớn thì hai số biểu diễn được liền kề càng cách xa (ở mức 10⁴ là 8)",
    "Về toán, trừ cùng một hằng số γ khỏi mọi logit không đổi softmax",
    "Trong số học hữu hạn thì khác; paper dựa vào đó để bão hoà logit"], size=16)

# 3.1 ------------------------------------------------------------------------
s = new_slide(EB3, "3.1 Mô hình nhân quả: head là mediator",
              "Mediator là biến trung gian: ảnh hưởng của đầu vào đi qua nó để tới đầu ra. Head ổn định H_S bám thị giác; head rủi ro H_R bám prior của system prompt. do(H_R) cắt đường tắt.")
add_pic(s, figpath(2), 0.89, 1.8, 11.56, 2.8, "Mô hình nhân quả của quá trình giải mã: quan sát và can thiệp")
text_card(s, 0.89, 4.7, 11.56, 2.2, [
    "Các attention head là mediator: thông tin từ đầu vào (ảnh, system prompt, văn bản) đi qua chúng để tới token đầu ra",
    "H_S bám bằng chứng thị giác; H_R tách khỏi thị giác và bám prior của system prompt, tạo đường tắt X_sys → H_R → Y_t",
    "Can thiệp do(H_R) cắt đường tắt; đầu ra cuối hoà hai phân phối: quan sát P_obs và can thiệp P_do"], size=16)

# 3.2 ------------------------------------------------------------------------
s = new_slide(EB3, "3.2 Fox: chẩn đoán, can thiệp, hợp nhất",
              "Bản đồ của cả phương pháp: đọc ba khối từ trái sang phải. Các slide sau lần lượt đi vào từng bước.")
add_pic(s, figpath(4), 0.89, 1.85, 11.56, 3.3, "Tổng quan Fox: chẩn đoán, can thiệp, giải mã thích ứng")
for k, (head, body) in enumerate((("① Chẩn đoán", "Tìm head rủi ro bằng chú ý vào system prompt và độ bất định thị giác"),
                                  ("② Can thiệp", "Bão hoà logit attention của các head đó để cắt đường tắt"),
                                  ("③ Hợp nhất", "Hoà phân phối quan sát và phân phối can thiệp bằng cổng JSD"))):
    x = 0.89 + k * 3.92
    add_card(s, x, 5.3, 3.72, 1.55, STRIP)
    add_text(s, x + 0.2, 5.38, 3.3, 0.4, [head], size=20, bold=True, color=BLUE, after=0)
    add_text(s, x + 0.2, 5.82, 3.35, 1.0, [body], size=16, color=NAVY, after=0)

# 3.3 ------------------------------------------------------------------------
s = new_slide(EB3, "3.3 Bước 1: tìm head rủi ro",
              "Chỉ xét hai bước quyết định: x_last (token cuối của prompt, nơi ảnh và văn bản được tổng hợp) và y_(t-1) (token vừa sinh). m_sys: head dựa vào system prompt bao nhiêu. H_vis: head dàn trải trên ảnh đến đâu. S là tích hai đại lượng.")
y = 1.85
for name, lab, sc in (("f_msys", "m_sys: chú ý dành cho system prompt", 1.2), ("f_ahat", "chuẩn hoá lại chỉ trên token ảnh", 1.05),
                      ("f_hvis", "H_vis: entropy, độ phân tán chú ý trên ảnh", 1.2), ("f_S", "S: điểm rủi ro kết hợp", 1.3)):
    add_text(s, 0.89, y, 7.5, 0.3, [lab], size=15, bold=True, color=BLUE, after=0)
    y += 0.32 + formula(s, name, 0.89, y + 0.32, 7.5, scale=sc, align="center") + 0.1
text_card(s, 8.65, 1.85, 3.8, 4.9, [
    "Chỉ xét hai bước quyết định: x_last (token cuối prompt, nơi ảnh và văn bản gặp nhau) và y_(t−1) (token vừa sinh)",
    "m_sys cao: head dựa nhiều vào system prompt",
    "H_vis cao: head nhìn ảnh nhưng dàn trải, không bám được bằng chứng",
    "S là tích: chỉ head thoả cả hai điều kiện mới bị coi là rủi ro; giữ k = 0,45 head mỗi layer (LLaVA-1.5)"], size=15)

# 3.4 ------------------------------------------------------------------------
s = new_slide(EB3, "3.4 Điểm S có chẩn đoán được ảo giác",
              "Kiểm tra thực nghiệm cho bước chẩn đoán: S tách mẫu ảo giác khỏi mẫu đúng (AUC 0,818) và phân phối của mẫu ảo giác lệch về S cao.")
add_pic(s, panel("fig_03a"), 0.89, 1.85, 5.6, 3.3, "ROC của điểm rủi ro S")
caption(s, 0.89, 5.15, 5.6, "ROC của S: AUC = 0,818", size=14)
add_pic(s, panel("fig_03b"), 6.85, 1.85, 5.6, 3.3, "Phân phối điểm rủi ro S")
caption(s, 6.85, 5.15, 5.6, "Mẫu ảo giác (cam) lệch về S cao", size=14)
text_card(s, 0.89, 5.6, 11.56, 1.3, ["Mẫu ảo giác có S cao: head vừa dựa vào system prompt, vừa mất bám thị giác. Đây là bằng chứng rằng S định vị đúng cơ chế ảo giác"], size=17)

# 3.6 ------------------------------------------------------------------------
s = new_slide(EB3, "3.6 Bước 2: can thiệp bằng bão hoà logit",
              "Với head thuộc H_R tại các bước quyết định: trừ hằng số lớn γ khỏi attention logit rồi chiếu về dtype. Softmax bất biến theo phép dịch trong số học chính xác nên paper dựa vào độ chính xác số hữu hạn. Nói đây là mô tả của paper.")
y = 1.85
for name, lab in (("f_inter", "Sửa attention logit của head rủi ro"), ("f_Atilde", "Attention sau can thiệp")):
    add_text(s, 0.89, y, 7.5, 0.3, [lab], size=15, bold=True, color=BLUE, after=0)
    y += 0.32 + formula(s, name, 0.89, y + 0.32, 7.5, scale=1.15, align="center") + 0.2
text_card(s, 8.65, 1.85, 3.8, 4.9, [
    "Với head rủi ro tại các bước quyết định: trừ một hằng số lớn γ khỏi logit rồi chiếu về dtype của mô hình",
    "Theo paper: làm mất các biến thiên nhỏ mã hoá prior giả, đưa đường tắt về nền nhiễu; đỉnh chú ý đủ mạnh vẫn sống sót",
    "Lưu ý: softmax bất biến theo phép dịch trong số học chính xác; hiệu ứng dựa vào độ chính xác số hữu hạn",
    "Head khác giữ nguyên; không huấn luyện lại"], size=15)

# 3.7 ------------------------------------------------------------------------
s = new_slide(EB3, "3.7 Bước 3: hợp nhất bằng cổng JSD",
              "Mỗi bước có hai logit: z_obs và z_do. d_t đo độ bất đồng (JSD trên tập ứng viên cắt đuôi). Đồng thuận: hệ số cố định α khuếch đại nhánh can thiệp. Bất đồng: λ_t = d_t. Rồi softmax để sinh token.")
y = 1.85
for name, lab, sc in (("f_Vt", "Tập ứng viên: token có xác suất đủ lớn", 1.05), ("f_dt", "d_t: độ bất đồng giữa hai nhánh (JSD)", 1.05),
                      ("f_lambda", "λ_t: hệ số hợp nhất", 1.05), ("f_zfinal", "Logit cuối, rồi softmax để sinh token", 1.05)):
    add_text(s, 0.89, y, 7.5, 0.3, [lab], size=15, bold=True, color=BLUE, after=0)
    y += 0.32 + formula(s, name, 0.89, y + 0.32, 7.5, scale=sc, align="center") + 0.1
text_card(s, 8.65, 1.85, 3.8, 4.9, [
    "Mỗi bước sinh hai phân phối: P_obs (bình thường) và P_do (đã can thiệp)",
    "d_t lớn: hai nhánh bất đồng",
    "Đồng thuận (d_t < τ_JS): khuếch đại nhánh can thiệp với hệ số cố định α",
    "Bất đồng: λ_t = d_t, hiệu chỉnh thận trọng để giữ độ trôi chảy",
    "Mặc định α = 2, β = 0,1, τ_JS = 0,2"], size=15)

# 4.1 ------------------------------------------------------------------------
s = new_slide(EB4, "4.1 Mô hình và baseline được so sánh",
              "Ba LVLM chính, năm baseline inference-time, cùng một chiến lược giải mã. Mọi thí nghiệm của paper chạy trên A100.")
rows = [["Thành phần", "Nội dung"],
        ["LVLM", "LLaVA-1.5, InstructBLIP, Shikra; thêm Qwen3-VL-8B và InternVL3-8B để kiểm tra khả năng tổng quát hoá"],
        ["Baseline", "VCD, ICD: contrastive decoding, phạt language prior · OPERA: phạt sự tin cậy quá mức · SID · CausalMM: phân tích nhân quả bằng phản thực ở đầu vào"],
        ["Giải mã", "Nucleus sampling p = 0,9, T = 1,0 cho mọi phương pháp (OPERA dùng beam search)"],
        ["Fox", "α = 2, β = 0,1; (k, τ_JS) = (0,45; 0,2) cho LLaVA-1.5, (0,4; 0,2) cho InstructBLIP và Shikra"],
        ["Phần cứng", "GPU NVIDIA A100 (nhóm chạy lại trên Kaggle 2×T4, nên mức tuyệt đối có thể khác)"]]
add_table(s, 0.89, 1.9, 11.56, [2.0, 9.56], lefty(rows), size=17, row_h=0.8, name="Mô hình và baseline")

# 4.2 ------------------------------------------------------------------------
s = new_slide(EB4, "4.2 Benchmark và độ đo",
              "POPE: hỏi có hay không về từng vật thể. CHAIR: đếm vật thể bịa trong caption. MME: điểm tri giác theo tập con. GPT-4V: giám khảo cho văn bản mở. Capability preservation: MMBench, MathVista.")
rows = [["Benchmark", "Đo cái gì", "Cách đo"],
        ["POPE", "Mô hình có bịa sự tồn tại của vật thể không: hỏi “Có X trong ảnh không?”, trả lời Yes/No", "Accuracy và F1 (cao hơn là tốt hơn); ba split Random, Popular, Adversarial, Adversarial khó nhất vì chọn vật thể hay đi kèm vật thể có trong ảnh"],
        ["CHAIR", "Ảo giác khi mô tả ảnh dài (captioning) trên ảnh COCO", "CHAIR_S: tỉ lệ caption có vật thể bịa; CHAIR_I: tỉ lệ vật thể bịa trên vật thể được nêu (thấp hơn là tốt hơn)"],
        ["MME", "Khả năng tri giác theo từng tập con: Existence, Count, Position, Color", "Điểm theo tập con và tổng điểm (cao hơn là tốt hơn)"],
        ["GPT-4V", "Chất lượng văn bản mở, GPT-4V làm giám khảo", "Correctness (độ đúng) và Detailedness (độ chi tiết)"],
        ["MMBench, MathVista", "Kiểm tra Fox không làm hỏng khả năng suy luận chung", "Accuracy; so với Sampling"]]
add_table(s, 0.89, 1.85, 11.56, [2.1, 4.3, 5.16], lefty(rows), size=15, row_h=0.85, name="Benchmark và độ đo")

# 4.3 ------------------------------------------------------------------------
s = new_slide(EB4, "4.3 Kết quả POPE trên LLaVA-1.5",
              "Fox đạt Accuracy 81,93% ở Adversarial, split khó nhất. Mỗi ô: số của paper (xám) và số nhóm tự chạy lại (Ours). Nền ô cho biết mức lệch.")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T1[P.LLAVA][m][i], D1["table1"][P.LLAVA][m][i]) for i in range(3)]) for m in P.METHODS]
pe_table(s, ["Random", "Popular", "Adversarial"], rows, 1.0, first_w=2.0, size=15, row_h=0.4, name="POPE LLaVA-1.5")
text_card(s, 0.89, 5.55, 11.56, 1.4, [
    "Fox cao nhất ở Adversarial (81,93), split chứa nhiều bẫy ngôn ngữ nhất",
    "Fox − Sampling ở Adversarial: paper +5,16, Ours +5,03 (10 seed)"], size=17)

# 4.4 ------------------------------------------------------------------------
s = new_slide(EB4, "4.4 Kết quả CHAIR trên LLaVA-1.5",
              "CHAIR_S và CHAIR_I càng thấp càng tốt. Fox thấp nhất trên mọi backbone trong paper; giảm CHAIR_I tương đối 16,2% (LLaVA-1.5) và 29,1% (InstructBLIP) so với SID.")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T2[P.LLAVA][m][i], D1["table2"][P.LLAVA][m][i]) for i in range(2)]) for m in P.METHODS]
pe_table(s, ["CHAIR_S", "CHAIR_I"], rows, 2.0, first_w=2.4, size=15, row_h=0.38, name="CHAIR LLaVA-1.5")
text_card(s, 0.89, 5.55, 11.56, 1.4, [
    "Fox thấp nhất: CHAIR_S 46,40, CHAIR_I 12,90; CHAIR_I giảm 16,2% (LLaVA-1.5) và 29,1% (InstructBLIP) so với SID",
    "Cả hai chỉ số cùng giảm. Ours: Fox − Sampling = −6,98 CHAIR_S (paper −11,20)"], size=16)

# 4.5 ------------------------------------------------------------------------
s = new_slide(EB4, "4.5 Ablation: head và cổng JSD",
              "Trái: cùng ngân sách K head, chọn head theo chẩn đoán hơn chọn ngẫu nhiên. Phải: hợp nhất kiểu hybrid (Eq. 7) tốt hơn luôn cố định hoặc luôn động.")
add_pic(s, figpath(8), 0.89, 1.85, 5.6, 3.1, "Hiệu của head chẩn đoán trừ head ngẫu nhiên theo K")
caption(s, 0.89, 4.95, 5.6, "Chọn theo chẩn đoán hơn chọn ngẫu nhiên ở mọi K", size=14)
nm = {"fixed": "Luôn cố định (λ = α)", "dynamic": "Luôn động (λ = d_t)", "hybrid": "Hybrid (Eq. 7)"}
rows = [(nm[f], [(P.T14[f][i], D2["table14"][f][i]) for i in range(3)]) for f in P.T14]
pe_table(s, ["CHAIR_S", "CHAIR_I", "F1"], rows, 1.5, y=1.95, first_w=1.7, size=11, row_h=0.5, name="Chiến lược hợp nhất", x=6.7, w=5.75)
text_card(s, 0.89, 5.4, 11.56, 1.5, [
    "Chọn head theo chẩn đoán hơn chọn ngẫu nhiên: Mean Acc +0,36 đến +1,16 tuỳ K (paper). Ours: head ngẫu nhiên +4,54 so với +5,03 của Fox",
    "Hybrid cho CHAIR và F1 tốt nhất so với luôn cố định hoặc luôn động"], size=16)

# 4.6 ------------------------------------------------------------------------
s = new_slide(EB4, "4.6 Giảm ảo giác, giữ độ chi tiết",
              "GPT-4V chấm Correctness và Detailedness; cả hai đều tăng nên Fox không đạt kết quả nhờ mô tả né tránh. Ví dụ POPE: baseline trả lời Yes cho vật thể không tồn tại, Fox trả lời No.")
add_pic(s, figpath(6), 0.89, 1.85, 6.6, 3.7, "GPT-4V chấm độ đúng và độ chi tiết trên ba backbone")
caption(s, 0.89, 5.55, 6.6, "GPT-4V: Correctness và Detailedness", size=14)
add_pic(s, figpath(11), 7.8, 1.85, 4.65, 3.7, "Ví dụ POPE: baseline trả lời Yes, Fox trả lời No")
caption(s, 7.8, 5.55, 4.65, "Ví dụ POPE: Fox sửa lỗi existence bias", size=14)
text_card(s, 0.89, 5.95, 11.56, 1.0, ["LLaVA-1.5: Correctness 5,89 → 7,04, Detailedness 5,82 → 6,19: ít ảo giác hơn mà vẫn chi tiết"], size=17)

# 5 --------------------------------------------------------------------------
s = new_slide(EB5, "5 Kết luận và giới hạn",
              "Ba thành phần của Fox và kết quả; giới hạn do chính paper nêu.")
items = (("Chẩn đoán", "Tìm head rủi ro bằng chú ý vào system prompt và độ bất định thị giác: S = m_sys · H_vis"),
         ("Can thiệp", "Bão hoà logit attention của head rủi ro để cắt đường tắt, không huấn luyện lại"),
         ("Hợp nhất", "Cổng JSD hoà giải nhánh quan sát và nhánh can thiệp"),
         ("Kết quả", "Giảm ảo giác trên POPE, CHAIR, MME với độ trễ cùng cỡ contrastive decoding"))
for k, (head, body) in enumerate(items):
    y = 1.9 + k * 1.2
    add_card(s, 0.89, y, 7.5, 1.05)
    add_badge(s, 1.05, y + 0.27, str(k + 1), d=0.5)
    add_text(s, 1.7, y + 0.05, 6.6, 0.4, [head], size=22, bold=True, after=0)
    add_text(s, 1.7, y + 0.45, 6.6, 0.6, [body], size=15, color=INK, after=0)
text_card(s, 8.65, 1.9, 3.8, 4.7, [
    "Không bảo đảm đúng sự thật",
    "Chỉ kiểm tra chủ yếu trên benchmark theo vật thể",
    "Hướng tương lai: lỗi quan hệ, thuộc tính, đếm; video-language"], size=17, title="Giới hạn")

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
s = new_slide(APPX_EB, "A.1  Phản chứng cho giả định (Figure 1a, Figure 12)",
              "• Fig 1a: boxplot và histogram m_V,tail của mẫu đúng và ảo giác chồng lên nhau\n• Fig 12: hai cửa sổ tail=32 (hiệu +0,0013) và tail=1 (hiệu +0,0018)\n• Cường độ chú ý thị giác toàn cục không phân biệt được ảo giác")
add_pic(s, panel("fig_01a"), 0.89, 1.95, 5.3, 3.5, "Figure 1a của paper: m_V,tail của mẫu đúng và mẫu ảo giác")
caption(s, 0.89, 5.45, 5.3, "Hình 1(a) của paper")
add_pic(s, figpath(12), 6.45, 1.95, 6.0, 3.5, "Figure 12 của paper: m_V,tail với tail=32 và tail=1")
caption(s, 6.45, 5.45, 6.0, "Hình 12 của paper (Appendix A.1): cửa sổ làm mượt và tức thời")
add_text(s, 0.89, 5.95, 11.56, 0.8, ["Phân bố m_V,tail của mẫu đúng và mẫu ảo giác chồng lên nhau ở cả hai cửa sổ: cường độ chú ý toàn cục không phân biệt được ảo giác"], size=18, color=NAVY, after=0)
fig_slide(APPX_EB, "A.2  Đỉnh chú ý ở system prompt (Figure 1b)", panel("fig_01b"), "Figure 1b: xác suất chú ý theo vị trí token, đỉnh ở vùng system",
          "Hình 1(b) của paper", ["Đỉnh chú ý nằm ở token system prompt (vùng System): đường tắt bệnh lý", "Global boost (PAI) không loại bỏ đỉnh này", "Inset: vùng system phóng to, so Baseline, Global boost, Ours"],
          "• Fig 1b: attention probability theo vị trí token tại bước quyết định\n• Vùng System, Image Tokens, User Query\n• Pathological shortcut: đỉnh ở system tokens\n• Global boost không xoá đỉnh; Ours giảm đỉnh", fw=8.8)
fig_slide(APPX_EB, "A.3  Can thiệp có chọn lọc (Figure 1c)", panel("fig_01c"), "Figure 1c: tăng chú ý thô so với can thiệp cấu trúc tại các mediator rủi ro",
          "Hình 1(c) của paper", ["Baseline: tăng chú ý thô trên mọi head và layer", "Ours: can thiệp phẫu thuật tại các mediator rủi ro (risky mediators)", "Các head còn lại giữ nguyên"],
          "• Fig 1c: Baseline (coarse attention boosting) so với Ours (surgical causal intervention)\n• Chỉ các head rủi ro bị can thiệp", fw=8.8)
s = new_slide(APPX_EB, "A.4  Đóng góp và ba câu hỏi nghiên cứu",
              "• RQ1 chẩn đoán: S = m_sys · H_vis\n• RQ2 can thiệp: bão hoà logit L̃ = Π_dtype(L − γ)\n• RQ3 phối hợp: cổng JSD, z_final = z_obs + λ_t · z_do")
items = (("RQ1 · Chẩn đoán", "Head nào, ở bước nào, mang đường tắt? Điểm S = m_sys · H_vis"),
         ("RQ2 · Can thiệp", "Cắt đường tắt mà giữ neo cấu trúc: bão hoà logit L̃ = Π_dtype(L − γ), không huấn luyện lại"),
         ("RQ3 · Phối hợp", "Hoà giải P_obs và P_do khi xung đột: cổng JSD, z_final = z_obs + λ_t · z_do"))
for k, (head, body) in enumerate(items):
    y = 2.0 + k * 1.5
    add_card(s, 0.89, y, 11.56, 1.3)
    add_badge(s, 1.1, y + 0.4, str(k + 1))
    add_text(s, 1.85, y + 0.12, 10.3, 0.45, [head], size=24, bold=True, after=0)
    add_text(s, 1.85, y + 0.65, 10.3, 0.55, [body], size=18, color=INK, after=0)
s = new_slide(APPX_EB, "A.5  Đầu vào, đầu ra và attention",
              "• X = (X_vis, X_sys, X_txt); Y = {y_1..y_L}; P(y_t | X, y_<t) = Softmax(F_θ(X, y_<t))\n• L = QKᵀ/√d_k là attention logit của head (l, h); A = Softmax(L)\n• Fox sửa L, sau đó A")
y = 1.95
for name in ("f_input", "f_output", "f_decode", "f_attention"):
    y += formula(s, name, 0.89, y, 11.0, scale=1.25, align="center") + 0.25
add_card(s, 0.89, 5.45, 11.56, 0.95, STRIP)
add_text(s, 1.14, 5.5, 11.1, 0.85, ["Token khoá chia ba nhóm: I_sys (system prompt), I_vis (ảnh), I_txt (văn bản)"], size=18, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, after=0)
s = new_slide(APPX_EB, "A.6  Đường tắt nhân quả (Figure 2a)",
              "• H_S: mediator ổn định, bám bằng chứng thị giác\n• H_R: mediator rủi ro, khoá vào prior của system prompt\n• Đường tắt X_sys → H_R → Y; đường trung thực X_vis → H → Y")
formula(s, "f_shortcut", 0.89, 2.0, 5.7, scale=1.0, align="center")
add_card(s, 0.89, 3.3, 5.7, 3.1, STRIP)
add_text(s, 1.1, 3.45, 5.3, 2.9, ["H_S: mediator ổn định, bám bằng chứng thị giác", "H_R: mediator rủi ro, khoá vào prior của system prompt", "Đường tắt đi vòng qua bằng chứng thị giác"], size=17, color=NAVY, bullet=True, after=8)
add_pic(s, panel("fig_02a"), 6.85, 1.95, 5.6, 4.0, "Figure 2a của paper: SCM quan sát, đường tắt qua H_R màu đỏ")
caption(s, 6.85, 6.0, 5.6, "Hình 2(a) của paper")
fig_slide(APPX_EB, "A.7  Mô hình nhân quả: can thiệp (Figure 2b)", panel("fig_02b"), "Figure 2b: P_obs, P_do và Y_final",
          "Hình 2(b) của paper", ["do(H_R): can thiệp tại mediator rủi ro, cho P_do", "Y_final được hoà giải từ P_obs và P_do"],
          "• SCM can thiệp: do(H_R) cắt đường tắt\n• Y_final = hoà giải P_obs và P_do (Eq. 1: Y_final ~ Softmax(f_gate(z_obs, z_do)))", fw=7.0)
s = new_slide(APPX_EB, "A.8  Insight I: lệch cấu trúc động",
              "• Ảo giác là lệch cấu trúc động\n• Trục thời gian: Q = {x_last (multimodal handshake), y_(t−1) (autoregressive anchor)}\n• Trục không gian: head có S = m_sys · H_vis cao")
add_text(s, 0.89, 1.95, 11.56, 0.5, ["Ảo giác là lệch cấu trúc động, không phải thiếu chú ý"], size=22, bold=True, color=NAVY, after=0)
for k, (head, body) in enumerate((("Trục thời gian: bước nào?", ["Q = {x_last, y_(t−1)}", "x_last: token cuối của tiền tố, nơi ảnh và văn bản gặp nhau (multimodal handshake)", "y_(t−1): token vừa sinh, neo của giải mã tự hồi quy"]),
                                  ("Trục không gian: head nào?", ["Head dựa vào system prompt và mất bám thị giác", "Điểm S = m_sys · H_vis", "Top-k head, layer sớm đến giữa"]))):
    x = 0.89 + k * 5.9
    add_card(s, x, 2.7, 5.66, 3.7)
    add_text(s, x + 0.3, 2.85, 5.1, 0.5, [head], size=22, bold=True, color=BLUE, after=0)
    add_text(s, x + 0.3, 3.6, 5.1, 2.7, body, size=17, color=NAVY, bullet=True, after=8)
fig_slide(APPX_EB, "A.9  Tác động lên một head (Figure 15)", os.path.join(FIG, "panels", "fig_15_redraw.png"), "Figure 15a: head rủi ro trước và sau can thiệp, Layer 2 Head 23",
          "Hình 15(a) của paper (Appendix A.4): Layer 2, Head 23", ["Trái: baseline; phải: sau can thiệp", "Độ tin cậy vào system giảm từ 84,05% xuống 7,39%", "Bản đồ chú ý thị giác: entropy 4,36 → 2,76"],
          "• Fig 15a: ví dụ một head rủi ro\n• System reliance 84,05% (baseline) → 7,39% (can thiệp)\n• Visual attention entropy H = 4,36 → 2,76", fw=9.0)
fig_slide(APPX_EB, "A.10  Vai trò của cổng JSD (Figure 19)", figpath(19), "Figure 19: giải mã không có cổng JSD mất thông tin ngữ cảnh",
          "Hình 19 của paper (Appendix)", ["Không có cổng JSD: caption mất thông tin ngữ cảnh", "Có cổng (Fox): caption đúng"],
          "• Fig 19: so sánh caption LLaVA-1.5, decoding without JSD, Fox\n• Gate bảo toàn ngữ cảnh", ours="số ở slide Table 14 phía trước.", fw=7.0)
fig_slide(APPX_EB, "A.11  MME (Figure 5)", figpath(5), "Figure 5: điểm MME theo tập con trên LLaVA-1.5 và InstructBLIP",
          "Hình 5 của paper: MME trên LLaVA-1.5 và InstructBLIP", ["Điểm theo tập con: Existence, Count, Position, Color, Total", "So Sampling, VCD, ICD, SID, Fox", "Fox được báo là tăng tổng điểm trên mọi backbone"],
          "• Fig 5: MME theo tập con, hai backbone\n• Ours: bộ chấm MME tự viết", ours="fox off − Fox = +58,4 điểm (10 seed; khoảng 90%: +44,9 đến +71,9).")
s = new_slide(APPX_EB, "A.12  Ablation: layer và head (Figure 7, 8)",
              "• Fig 7: |AUC − 0,5| của H_vis theo layer; khung đỏ: vùng can thiệp (2–13)\n• Fig 8: head chẩn đoán hơn head ngẫu nhiên ở mọi K (chênh 0,36 đến 1,16 Mean Acc)")
add_pic(s, figpath(7), 0.89, 1.95, 5.6, 3.6, "Figure 7 của paper: độ mạnh chẩn đoán của H_vis theo layer")
caption(s, 0.89, 5.55, 5.6, "Hình 7 của paper: vùng layer can thiệp")
add_pic(s, figpath(8), 6.85, 1.95, 5.6, 3.6, "Figure 8 của paper: hiệu của head chẩn đoán trừ head ngẫu nhiên theo K")
caption(s, 6.85, 5.55, 5.6, "Hình 8 của paper: head chẩn đoán so với ngẫu nhiên")
add_text(s, 6.85, 5.95, 5.6, 0.8, [[("Ours: ", {"bold": True, "color": BLUE}), ("head ngẫu nhiên +4,54 so với +5,03 của Fox (POPE-Adversarial).", {})]], size=15, color=NAVY, after=0)
s = new_slide(APPX_EB, "A.13  Ablation: truy vấn và hợp nhất (Table 12, 14)",
              "• Table 12: x_last + y_(t−1) cho Acc 85,99, CHAIR_S 46,40 (Ours: POPE-adversarial, 3 seed; y_(t−1) only chưa chạy)\n• Table 14: hybrid (Eq. 7) so với fixed và dynamic; Ours: F1 mức đối tượng của CHAIR")
names = {"random": "Random token", "mean_all": "Mean-pool (all tokens)", "x_last": "x_last only", "y_prev": "y_(t−1) only", "both": "x_last + y_(t−1) (Fox)"}
rows = [(names[a], [(P.T12[a][i], D2["table12"][a][i]) for i in range(4)]) for a in P.T12]
pe_table(s, ["Acc", "F1", "CHAIR_S", "CHAIR_I"], rows, 1.5, y=1.85, first_w=3.0, size=13, row_h=0.36, name="Table 12")
nm = {"fixed": "Always fixed (λ = α)", "dynamic": "Always dynamic (λ = d_t)", "hybrid": "Hybrid, Eq. (7)"}
rows = [(nm[f], [(P.T14[f][i], D2["table14"][f][i]) for i in range(3)]) for f in P.T14]
pe_table(s, ["CHAIR_S", "CHAIR_I", "F1"], rows, 1.5, y=4.55, first_w=3.0, size=13, row_h=0.36, name="Table 14")
add_text(s, 0.89, 6.45, 11.56, 0.4, ["Trên: Table 12 (vị trí truy vấn). Dưới: Table 14 (chiến lược hợp nhất). " + LEG], size=11, color=GREY, after=0)
fig_slide(APPX_EB, "A.14  Độ nhạy siêu tham số (Figure 9)", figpath(9), "Figure 9: CHAIR_S, CHAIR_I và F1 theo k, τ_JS và β trên LLaVA-1.5",
          "Hình 9 của paper: đường nét đứt là Sampling; InstructBLIP và Shikra ở phụ lục", None,
          "• Fig 9: ba lần quét k, τ_JS, β\n• Fig 16, 17: InstructBLIP và Shikra", fw=11.56)
s = new_slide(APPX_EB, "A.15  Ví dụ định tính (Figure 11, 10)",
              "• Fig 11: ví dụ POPE, baseline trả lời Yes cho vật thể không tồn tại, Fox trả lời No\n• Fig 10: caption LLaVA, VCD, Fox cho cùng một ảnh; chữ đỏ là ảo giác")
add_pic(s, figpath(11), 0.89, 1.95, 4.4, 4.45, "Figure 11 của paper: ví dụ POPE trên ba backbone")
caption(s, 0.89, 6.45, 4.4, "Hình 11 của paper: POPE")
add_pic(s, figpath(10), 5.6, 1.95, 6.85, 4.45, "Figure 10 của paper: caption của LLaVA, VCD và Fox")
caption(s, 5.6, 6.45, 6.85, "Hình 10 của paper: mô tả ảnh (chữ đỏ: ảo giác)")
k = [15]
# 2.5 ------------------------------------------------------------------------
k[0] += 1
fig_slide(APPX_EB, f"A.{k[0]}  Dựa vào system prompt và ảo giác", figpath(13), "ROC của độ tin cậy vào system prompt với hai cửa sổ tail",
          "Nguồn: paper, Figure 13 (Appendix A.3)", ["Độ tin cậy vào system prompt: mức mô hình dựa vào system prompt, gộp mọi head",
          "ROC tách được mẫu ảo giác khỏi mẫu đúng: AUC 0,7626 (tail = 32) và 0,8226 (tail = 1)",
          "Cùng với slide trước: ảo giác gắn với việc dựa vào system prompt, không phải thiếu chú ý ảnh"],
          "Bằng chứng định lượng cho đường tắt; Figure 1(b) chỉ là một ví dụ.", fw=7.2)

# 3.7 ------------------------------------------------------------------------
k[0] += 1
s = new_slide(APPX_EB, f"A.{k[0]}  Tổng quát hoá sang backbone mới",
              "Qwen3-VL-8B và InternVL3-8B, dùng siêu tham số mặc định chung, không tinh chỉnh riêng. Fox vẫn cải thiện POPE-Adversarial và giảm hai độ đo CHAIR (theo paper).")
rows = []
for bb in ("Qwen3-VL-8B", "InternVL3-8B"):
    for m in ("sampling", "fox"):
        rows.append((f"{bb} · {'Sampling' if m == 'sampling' else 'Fox'}", [(P.T10[bb][m][i], D2["table10"][bb][m][i]) for i in range(4)]))
pe_table(s, ["POPE Acc", "POPE F1", "CHAIR_S", "CHAIR_I"], rows, 1.5, first_w=3.2, size=15, row_h=0.5, name="Backbone mới")
text_card(s, 0.89, 5.0, 11.56, 1.9, [
    "Theo paper: trên cả hai backbone Fox đều tăng Accuracy và F1 của POPE-Adversarial và giảm CHAIR_S, CHAIR_I",
    "Ours có thể khác chiều (Qwen3-VL cần câu lệnh trả lời một từ): đọc cột Ours cần thận trọng"], size=16)

# 3.8 ------------------------------------------------------------------------
k[0] += 1
s = new_slide(APPX_EB, f"A.{k[0]}  Chi phí suy luận",
              "Fox chạy hai lượt: quan sát và can thiệp. Độ trễ cùng cỡ VCD và SID (206 ms so với 204 và 202 ms mỗi token, paper). Ours đo trên 2×T4 nên chỉ so được tỉ lệ.")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T6[m][0], D2["table6"][m][0]), (P.T6[m][1], D2["table6"][m][1]), (P.T6[m][2], D2["table6"][m][2])]) for m in P.T6]
pe_table(s, ["1/token (ms)", "10/token (ms)", "ACC (%)"], rows, 20.0, first_w=2.6, size=15, row_h=0.45, name="Độ trễ")
text_card(s, 0.89, 5.3, 11.56, 1.6, [
    "Fox cần hai lượt suy luận (quan sát và can thiệp), nên độ trễ cùng cỡ các phương pháp contrastive decoding (VCD, SID)",
    "Paper: A100; Ours: 2×T4, mức tuyệt đối khác, chỉ tỉ lệ so với Sampling so được (paper 1,87×, Ours 2,03×)"], size=16)



def appx_fig(n, title, descr):
    k[0] += 1
    fig_slide(APPX_EB, f"Phụ lục A.{k[0]}  Hình {n}: {title}", figpath(n), descr, f"Hình {n} của paper: {title}", None, f"• Fig {n}: {title}", fw=11.56)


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
s = new_slide(APPX_EB, f"Phụ lục A.{k[0]}  Table 7: độ nhạy của α", "• Table 7: Mean Acc và Mean F1 theo α")
rows = [(f"α = {a}", [(P.T7[a][i], D2["table7"][a][i]) for i in range(2)]) for a in P.T7]
pe_table(s, ["Mean Acc", "Mean F1"], rows, 1.0, first_w=3.0, name="Table 7")
add_text(s, 0.89, 4.5, 11.56, 0.9, ["Paper: trung bình ba split. Ours: chỉ POPE-adversarial, giải mã tham lam, một seed. " + LEG], size=13, color=GREY, after=0)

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
groups = {}
for title, pg in MAIN_SLIDES:
    groups.setdefault(title[0], []).append((re.sub(r"\s*\([^)]*\)\s*$", "", title), pg))
ref_page = PAGES["ref"][0]
for col, secs in ((0.45, ["1", "2"]), (4.7, ["3"]), (8.95, ["4", "5", "ref"])):
    y = 1.9
    for k in secs:
        head = SECTION_NAMES.get(k, "Tài liệu tham khảo")
        subs = groups.get(k, [])
        add_text(toc, col, y, 3.7, 0.4, [head], size=20, bold=True, after=0)
        if not subs:
            pg_txt = str(ref_page) if k == "ref" else pages(k)
            add_text(toc, col + 3.55, y, 0.6, 0.4, [pg_txt], size=16, color=INK, align=PP_ALIGN.RIGHT, after=0)
        y += 0.42
        for sub, pg in subs:
            add_text(toc, col + 0.2, y, 3.5, 0.3, [sub], size=13, color=INK, after=0)
            add_text(toc, col + 3.55, y, 0.6, 0.3, [str(pg)], size=13, color=INK, align=PP_ALIGN.RIGHT, after=0)
            y += 0.33
        y += 0.15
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
