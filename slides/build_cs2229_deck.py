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
        add_text(s, x + 0.2, 2.1, w - 0.4, 3.2, bullets, size=16, color=NAVY, bullet=True, after=8)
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
SECTION_NAMES = {"1": "1  Bối cảnh", "2": "2  Phương pháp Fox", "3": "3  Thực nghiệm", "4": "4  Kết luận"}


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
# paper flow, 15-minute talk: main slides only; every other item is in the appendix (reason per item in docs/SLIDES.md)
# --------------------------------------------------------------------------- #
EB1, EB2, EB3, EB4 = "1 · BỐI CẢNH", "2 · PHƯƠNG PHÁP FOX", "3 · THỰC NGHIỆM", "4 · KẾT LUẬN"


s = new_slide(EB1, "1.1 Ảo giác và giả định cường độ chú ý",
              "• Ảo giác: LVLM nêu vật thể không có trong ảnh\n• Giải pháp suy luận: PAI, VCD, ICD, OPERA, SID; phân tích nhân quả: CausalMM\n• Giả định: ảo giác do chú ý thị giác quá ít; m_V,tail = khối lượng chú ý lên token ảnh trên `tail` bước cuối\n• Fox: can thiệp bên trong mạng, không huấn luyện lại")
formula(s, "f_hallu", 0.89, 1.95, 11.5, scale=1.3, align="center")
add_card(s, 0.89, 3.2, 11.56, 3.2, STRIP)
add_text(s, 1.14, 3.35, 11.1, 3.0,
         ["Giải pháp lúc suy luận: tăng chú ý thị giác (PAI), tương phản đầu vào (VCD, ICD), phạt tự tin quá mức (OPERA, SID); phân tích nhân quả ở đầu vào: CausalMM",
          "Giả định cường độ chú ý: ảo giác xuất hiện khi chú ý thị giác quá ít; đo bằng m_V,tail (khối lượng chú ý lên token ảnh, trung bình trên `tail` bước cuối)",
          "Fox: can thiệp bên trong mạng ở mức head, không huấn luyện lại"], size=18, color=NAVY, bullet=True, after=10)


s = new_slide(EB1, "1.2 Phản chứng và đường tắt (Figure 1a, 1b)",
              "• Fig 1a: m_V,tail của mẫu đúng và ảo giác chồng lên nhau, cường độ chú ý toàn cục không phân biệt được ảo giác\\n• Fig 1b: đỉnh chú ý ở token system prompt (đường tắt bệnh lý); global boost không loại bỏ đỉnh")
add_pic(s, panel("fig_01a"), 0.89, 1.95, 5.2, 3.5, "Figure 1a của paper: m_V,tail của mẫu đúng và mẫu ảo giác")
caption(s, 0.89, 5.45, 5.2, "Hình 1(a): cường độ chú ý không phân biệt ảo giác")
add_pic(s, panel("fig_01b"), 6.4, 1.95, 6.05, 3.5, "Figure 1b của paper: đỉnh chú ý ở system prompt")
caption(s, 6.4, 5.45, 6.05, "Hình 1(b): đỉnh chú ý ở system prompt, global boost không loại bỏ")
add_text(s, 0.89, 5.95, 11.56, 0.8, ["Không tìm thấy khác biệt có ý nghĩa của m_V,tail; cơ chế: đường tắt từ system prompt qua các head rủi ro"], size=18, color=NAVY, after=0)

s = new_slide(EB2, "2.1 Mô hình nhân quả (Figure 2)",
              "• H_S: mediator ổn định; H_R: mediator rủi ro, khoá vào prior của system prompt\\n• Quan sát: đường tắt X_sys → H_R → Y\\n• Can thiệp do(H_R): Y_final hoà giải P_obs và P_do")
formula(s, "f_shortcut", 0.89, 6.0, 11.5, scale=1.0, align="center")
add_pic(s, figpath(2), 0.89, 1.95, 11.56, 3.9, "Figure 2 của paper: mô hình nhân quả, quan sát và can thiệp")

s = fig_slide(EB2, "2.2 Tổng quan Fox (Figure 4)", figpath(4), "Figure 4: khung tổng quan của Fox",
              "Hình 4 của paper: (1) chẩn đoán nhân quả · (2) can thiệp bằng bão hoà số học · (3) giải mã thích nghi", None,
              "• Bước 1: chẩn đoán nút rủi ro bằng m_sys và H_vis\n• Bước 2: can thiệp logit bằng bão hoà số học\n• Bước 3: giải mã thích nghi, cổng JSD\n• Đọc theo ba khối của hình ở các slide sau", fw=11.56)



s = new_slide(EB2, "2.3 Chẩn đoán head rủi ro (Eq. 2–4)",
              "• Eq 2: m_sys = khối lượng chú ý lên token system, trung bình trên Q\n• Eq 3: H_vis = entropy của chú ý chuẩn hoá trên token ảnh\n• Eq 4: S = m_sys · H_vis; top-k head (k = 0,45 ở LLaVA-1.5), layer sớm đến giữa (paper 2–13)")
y = 1.95
for name, sc in (("f_msys", 1.25), ("f_ahat", 1.1), ("f_hvis", 1.25), ("f_S", 1.3)):
    y += formula(s, name, 0.89, y, 7.6, scale=sc, align="center") + 0.18
add_card(s, 8.7, 1.95, 3.75, 4.45, STRIP)
add_text(s, 8.95, 2.1, 3.3, 4.2, ["m_sys: mức dựa vào system prompt", "H_vis: mức phân tán, mất bám thị giác", "S: tích, bộ lọc hội của hai điều kiện", "Giữ top-k head theo S (k = 0,45, LLaVA-1.5)", "Layer sớm đến giữa: paper nêu 2–13"], size=15, color=NAVY, bullet=True, after=6)


s = new_slide(EB2, "2.4 S chẩn đoán ảo giác (Figure 3)",
              "• Fig 3a: ROC của S, AUC ≈ 0,818\n• Fig 3b: histogram của S, mẫu ảo giác dịch về S cao")
add_pic(s, panel("fig_03a"), 0.89, 1.95, 5.5, 3.9, "Figure 3a của paper: ROC của điểm rủi ro chung S")
caption(s, 0.89, 5.9, 5.5, "Hình 3(a) của paper: AUC ≈ 0,818")
add_pic(s, panel("fig_03b"), 6.6, 1.95, 5.85, 3.9, "Figure 3b của paper: phân bố điểm S")
caption(s, 6.6, 5.9, 5.85, "Hình 3(b) của paper: mẫu ảo giác dịch về S cao")


fig_slide(EB2, "2.5 Độ tin cậy vào system prompt (Figure 13)", figpath(13), "Figure 13: ROC của độ tin cậy vào system prompt, tail=32 và tail=1",
          "Hình 13 của paper (Appendix A.3)", ["(a) tail = 32: ROC AUC = 0,7626", "(b) tail = 1: ROC AUC = 0,8226", "Độ tin cậy vào system prompt tách mẫu ảo giác khỏi mẫu đúng"],
          "• Fig 13: ROC của system reliance (tất cả head gộp) với hai cửa sổ\n• AUC 0,7626 (tail=32) và 0,8226 (tail=1)", fw=7.9)



s = new_slide(EB2, "2.6 Can thiệp: bão hoà logit (Eq. 5)",
              "• L̃ = Π_dtype(L − γ) cho head thuộc H_R; head khác giữ nguyên\n• Ã = Softmax(L̃)\n• γ ≈ 10⁴; Softmax bất biến theo phép dịch trong số học chính xác, hiệu ứng dựa trên độ chính xác số dtype")
y = 1.95
for name in ("f_inter", "f_Atilde"):
    y += formula(s, name, 0.89, y, 11.0, scale=1.45, align="center") + 0.3
add_card(s, 0.89, 4.5, 11.56, 1.9, STRIP)
add_text(s, 1.14, 4.62, 11.1, 1.7, ["Trừ hằng số lớn γ khỏi logit của các head rủi ro rồi chiếu về dtype của mô hình", "Softmax bất biến theo phép dịch trong số học chính xác; paper quy hiệu ứng cho độ chính xác số hữu hạn (dtype) và không đo số học này", "Mục tiêu: triệt đường tắt, giữ neo cấu trúc (khác với cắt tỉa hoặc che)"], size=19, color=NAVY, bullet=True, after=10)



s = new_slide(EB2, "2.7 Hợp nhất hai nhánh (Eq. 6–7)",
              "• V_t: token có P_obs > β · max P_obs; d_t = JSD(P_obs ‖ P_do) trên V_t\n• λ_t = α nếu d_t < τ_JS, ngược lại d_t\n• z_final = z_obs + λ_t · z_do\n• Mặc định α = 2, β = 0,1, τ_JS = 0,2")
y = 1.95
for name in ("f_Vt", "f_dt", "f_lambda", "f_zfinal"):
    y += formula(s, name, 0.89, y, 11.0, scale=1.15, align="center") + 0.2
add_card(s, 0.89, 5.9, 11.56, 0.6, STRIP)
add_text(s, 1.14, 5.92, 11.1, 0.56, [[("Mặc định: ", {"bold": True}), ("α = 2 · β = 0,1 · τ_JS = 0,2 · γ ≈ 10⁴ · k = 0,45 (LLaVA-1.5)", {})]], size=16, anchor=MSO_ANCHOR.MIDDLE, after=0)


s = new_slide(EB3, "3.1 Thiết lập và độ đo",
              "• Backbone: LLaVA-1.5, InstructBLIP, Shikra; Qwen3-VL-8B, InternVL3-8B ở Table 10\n• Baseline: Sampling, VCD, ICD, OPERA, CausalMM, SID\n• Nucleus sampling p = 0,9, T = 1,0 (OPERA: beam search)\n• POPE: Acc, F1; CHAIR_S, CHAIR_I (thấp hơn là tốt hơn)")
rows = [["Backbone", "LLaVA-1.5 · InstructBLIP · Shikra (Qwen3-VL-8B, InternVL3-8B ở Table 10)"],
        ["Baseline", "Sampling · VCD · ICD · OPERA · CausalMM · SID"],
        ["Benchmark", "POPE · CHAIR · MME · MMBench · MathVista · GPT-4V"],
        ["Giải mã", "Nucleus sampling p = 0,9, T = 1,0 (OPERA: beam search)"],
        ["Siêu tham số", "α = 2 · β = 0,1 · (k, τ_JS) = (0,45; 0,2) cho LLaVA-1.5"]]
add_table(s, 0.89, 1.95, 11.56, [2.2, 9.36], rows, header_rows=0, size=15, row_h=0.45, name="Thiết lập")
add_text(s, 0.89, 4.35, 5.6, 0.4, ["POPE: (I, q_o) → Yes/No"], size=17, bold=True, color=BLUE, after=0)
formula(s, "f_pope_acc", 0.89, 4.85, 5.6, scale=1.05)
add_text(s, 6.95, 4.35, 5.5, 0.4, ["CHAIR: caption (500 ảnh COCO val2014)"], size=17, bold=True, color=BLUE, after=0)
yy = 4.85
for name in ("f_chair_s", "f_chair_i"):
    yy += formula(s, name, 6.95, yy, 5.5, scale=0.9) + 0.2


s = new_slide(EB3, "3.2 POPE trên LLaVA-1.5 (Table 1)",
              "• Table 1, phần LLaVA-1.5: accuracy theo ba split\n• Fox: 89,33 / 86,70 / 81,93 (paper)\n• Ours: trung bình các seed hiện có; hàng VCD, ICD, CausalMM, SID do nhóm tự cài hoặc chạy lại")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T1[P.LLAVA][m][i], D1["table1"][P.LLAVA][m][i]) for i in range(3)]) for m in P.METHODS]
pe_table(s, ["Random", "Popular", "Adversarial"], rows, 1.0, first_w=2.0, name="Table 1 LLaVA-1.5")
add_text(s, 0.89, 6.1, 11.56, 0.8, [[("Fox − Sampling (Adversarial): ", {"bold": True}), ("paper +5,16 · Ours +5,03 [+4,68; +5,38], 10 seed. ", {}), (LEG, {"color": GREY, "size": 13})]], size=16, after=0)



s = new_slide(EB3, "3.3 CHAIR trên LLaVA-1.5 (Table 2)",
              "• Table 2, phần LLaVA-1.5: CHAIR_S và CHAIR_I\n• Fox: 46,40 và 12,90 (paper)\n• Tập 500 ảnh COCO của paper không nêu tên; năm lần rút ảnh cho CHAIR_S dịch 5,20 điểm")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T2[P.LLAVA][m][i], D1["table2"][P.LLAVA][m][i]) for i in range(2)]) for m in P.METHODS]
pe_table(s, ["CHAIR_S", "CHAIR_I"], rows, 2.0, first_w=2.4, name="Table 2 LLaVA-1.5")
add_text(s, 0.89, 6.1, 11.56, 0.8, [[("Fox − Sampling (CHAIR_S): ", {"bold": True}), ("paper −11,20 · Ours −6,98 [−9,25; −4,71]. ", {}), ("Tập 500 ảnh của paper không nêu tên (CHAIR_S dịch 5,20 điểm giữa các lần rút ảnh).", {"color": GREY, "size": 13})]], size=16, after=0)



s = new_slide(EB3, "3.4 Ablation: head và hợp nhất (Fig 8, Table 14)",
              "• Fig 8: head chẩn đoán hơn head ngẫu nhiên ở mọi K (chênh 0,36 đến 1,16 Mean Acc)\\n• Table 14: hybrid (Eq. 7) so với fixed (λ = α) và dynamic (λ = d_t)\\n• Ours: head ngẫu nhiên +4,54 so với +5,03 của Fox")
add_pic(s, figpath(8), 0.89, 1.95, 5.6, 3.5, "Figure 8 của paper: hiệu của head chẩn đoán trừ head ngẫu nhiên theo K")
caption(s, 0.89, 5.45, 5.6, "Hình 8 của paper: head chẩn đoán so với ngẫu nhiên")
add_text(s, 0.89, 5.9, 5.6, 0.8, [[("Ours: ", {"bold": True, "color": BLUE}), ("head ngẫu nhiên +4,54 so với +5,03 của Fox (POPE-Adversarial).", {})]], size=15, color=NAVY, after=0)
nm = {"fixed": "Always fixed (λ = α)", "dynamic": "Always dynamic (λ = d_t)", "hybrid": "Hybrid, Eq. (7)"}
rows = [(nm[f], [(P.T14[f][i], D2["table14"][f][i]) for i in range(3)]) for f in P.T14]
pe_table(s, ["CHAIR_S", "CHAIR_I", "F1"], rows, 1.5, y=2.05, first_w=1.6, size=11, row_h=0.5, name="Table 14", x=6.85, w=5.6)
add_text(s, 6.85, 4.85, 5.6, 0.9, ["Table 14: chiến lược hợp nhất. " + LEG], size=12, color=GREY, after=0)

s = new_slide(EB3, "3.5 Chất lượng mô tả (Figure 6, 11)",
              "• Fig 6: GPT-4V chấm độ đúng (ACC) và độ chi tiết (Detail); Fox cao nhất ở cả hai\\n• Fig 11: ví dụ POPE, baseline trả lời Yes cho vật thể không tồn tại, Fox trả lời No\\n• Paper gọi đánh giá GPT-4V là bằng chứng bổ sung (50 ảnh)")
add_pic(s, figpath(6), 0.89, 1.95, 6.6, 4.3, "Figure 6 của paper: ACC và Detail do GPT-4V chấm")
caption(s, 0.89, 6.3, 6.6, "Hình 6 của paper: GPT-4V (bằng chứng bổ sung)")
add_pic(s, figpath(11), 7.8, 1.95, 4.65, 4.3, "Figure 11 của paper: ví dụ POPE")
caption(s, 7.8, 6.3, 4.65, "Hình 11 của paper: ví dụ POPE")

s = new_slide(EB3, "3.6 Backbone mới và độ trễ (Table 10, 6)",
              "• Table 10: Qwen3-VL-8B và InternVL3-8B, POPE-Adversarial và CHAIR\\n• Table 6: Fox cần hai lượt suy luận; độ trễ cùng cỡ VCD và SID (paper: 1,87× Sampling)")
rows = []
for bb in ("Qwen3-VL-8B", "InternVL3-8B"):
    for m in ("sampling", "fox"):
        rows.append((f"{bb} · {'Sampling' if m == 'sampling' else 'Fox'}", [(P.T10[bb][m][i], D2["table10"][bb][m][i]) for i in range(4)]))
pe_table(s, ["POPE Acc", "POPE F1", "CHAIR_S", "CHAIR_I"], rows, 1.5, y=1.85, first_w=3.0, size=11, row_h=0.34, name="Table 10")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T6[m][0], D2["table6"][m][0]), (P.T6[m][1], D2["table6"][m][1]), (P.T6[m][2], D2["table6"][m][2])]) for m in P.T6]
pe_table(s, ["1/token (ms)", "10/token (ms)", "ACC (%)"], rows, 20.0, y=4.15, first_w=3.0, size=11, row_h=0.34, name="Table 6")
add_text(s, 0.89, 6.55, 11.56, 0.4, ["Trên: Table 10. Dưới: Table 6 (paper: 8×A100; Ours: 2×T4, chỉ so được tỉ lệ). " + LEG], size=11, color=GREY, after=0)

s = new_slide(EB4, "4 Kết luận và giới hạn",
              "• Chẩn đoán S = m_sys · H_vis; can thiệp L̃ = Π_dtype(L − γ); hợp nhất bằng cổng JSD; không huấn luyện lại\\n• Giới hạn (theo paper): không bảo đảm đúng sự thật; kiểm tra trên benchmark theo vật thể; hướng tương lai: quan hệ, thuộc tính, đếm, video")
items = (("Chẩn đoán", "Đường tắt từ system prompt qua các head rủi ro; điểm S = m_sys · H_vis"),
         ("Can thiệp", "Bão hoà logit attention: L̃ = Π_dtype(L − γ); không huấn luyện lại"),
         ("Hợp nhất", "Cổng JSD hoà giải P_obs và P_do: z_final = z_obs + λ_t · z_do"),
         ("Kết quả", "POPE, CHAIR, MME trên LLaVA-1.5, InstructBLIP, Shikra; chi phí ~2× suy luận"))
for k, (head, body) in enumerate(items):
    y = 1.95 + k * 1.1
    add_card(s, 0.89, y, 7.4, 0.95)
    add_badge(s, 1.05, y + 0.22, str(k + 1), d=0.5)
    add_text(s, 1.7, y + 0.04, 6.5, 0.4, [head], size=20, bold=True, after=0)
    add_text(s, 1.7, y + 0.46, 6.5, 0.5, [body], size=14, color=INK, after=0)
add_card(s, 8.55, 1.95, 3.9, 4.3, STRIP)
add_text(s, 8.8, 2.1, 3.4, 0.5, ["Giới hạn"], size=22, bold=True, color=BLUE, after=0)
add_text(s, 8.8, 2.75, 3.45, 3.4, ["Không bảo đảm đúng sự thật", "Kiểm tra chủ yếu trên benchmark theo vật thể", "Hướng tương lai: quan hệ, thuộc tính, đếm, video"], size=16, color=NAVY, bullet=True, after=8)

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
for col, secs in ((0.89, ["1", "2"]), (7.1, ["3", "4", "ref"])):
    y = 1.9
    for k in secs:
        head = SECTION_NAMES.get(k, "Tài liệu tham khảo")
        subs = groups.get(k, [])
        add_text(toc, col, y, 4.7, 0.36, [head], size=20, bold=True, after=0)
        if not subs:
            pg_txt = str(ref_page) if k == "ref" else pages(k)
            add_text(toc, col + 4.9, y, 0.9, 0.36, [pg_txt], size=16, color=INK, align=PP_ALIGN.RIGHT, after=0)
        y += 0.38
        for sub, pg in subs:
            add_text(toc, col + 0.35, y, 4.6, 0.3, [sub], size=13, color=INK, after=0)
            add_text(toc, col + 4.9, y, 0.9, 0.3, [str(pg)], size=13, color=INK, align=PP_ALIGN.RIGHT, after=0)
            y += 0.29
        y += 0.14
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
