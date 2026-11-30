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


_SUB = re.compile(r"_\(([^)]*)\)|_([A-Za-z0-9]+(?:,[A-Za-z]+)?)|\^\(([^)]*)\)")


def _runs_with_scripts(text):
    """Split text into (piece, 'sub' | 'sup' | None): x_last -> x + subscript(last), e^(x−γ) -> e + superscript(x−γ)."""
    out, pos = [], 0
    for m in _SUB.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], None))
        if m.group(3) is not None:
            out.append((m.group(3), "sup"))
        else:
            out.append((m.group(1) if m.group(1) is not None else m.group(2), "sub"))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], None))
    return out


def _add_scripted_runs(p, text, size, color, bold, italic=False):
    for piece, kind in _runs_with_scripts(text):
        r = p.add_run()
        r.text = piece
        set_run(r, size, color, bold, italic)
        if kind:
            r._r.get_or_add_rPr().set("baseline", "-25000" if kind == "sub" else "30000")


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
            _add_scripted_runs(p, text, o.get("size", size), o.get("color", color), o.get("bold", bold), o.get("italic", False))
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
    _add_scripted_runs(p, text, size, color, bold)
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
    size += 2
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


def caption(slide, x, y, w, text, size=15):
    return add_text(slide, x, y, w, 0.4, [text], size=size, color=GREY, after=0)


def tint(paper, ours, tol):
    """No traffic-light colouring of the Ours cells: paper and Ours are shown side by side, the numbers speak."""
    return None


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
        text_card(s, x, 1.95, w, 4.5 if not ours else 3.5, bullets, size=18)
        if ours:
            text_card(s, x, 5.55, w, 0.95, [[("Ours: ", {"bold": True}), (ours, {})]], size=15)
    return s


def fmt_ours(o, show_n):
    """Ours cell: (mean, n) -> mean; (mean, std, n) -> mean ± std (n seeds); one seed has no std."""
    if o is None:
        return "–"
    if o[0] == "mock":
        return fmt(o[1]) + "*"
    if len(o) == 2:
        return fmt(o[0])
    mean, sd, n = o
    if n == 1:
        return fmt(mean) + " (n=1)"
    return f"{fmt(mean)} ± {fmt(sd)}" + (f" (n={n})" if show_n else "")


def pe_table(s, groups, rows, tol, y=1.95, first_w=2.6, size=15, row_h=0.42, name=None, x=0.89, w=11.56, show_n=False, ours_share=0.5):
    """Paper | Ours pair of columns per group. rows: (label, [(paper, ours | None) ...]); ours = (mean, n) or (mean, std, n)."""
    n = len(groups)
    rr = [[""] + [g if k == 0 else "" for g in groups for k in (0, 1)], [""] + ["Paper", "Ours"] * n]
    for label, pairs in rows:
        row = [label]
        for pv, o in pairs:
            row += [(fmt(pv), {"color": GREY, "bold": False}), (fmt_ours(o, show_n), {"bold": True})]
        rr.append(row)
    unit = (w - first_w) / n
    cw = [first_w] + [unit * (1 - ours_share), unit * ours_share] * n
    tbl = add_table(s, x, y, w, cw, rr, header_rows=2, size=size, row_h=row_h, name=name)
    for g in range(n):
        tbl.cell(0, 1 + 2 * g).merge(tbl.cell(0, 2 + 2 * g))
    return tbl


LEG = "“–”: paper hoặc nhóm không có số."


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
    _add_scripted_runs(t.text_frame.paragraphs[0], title, 30, NAVY, True)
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
SECTION_NAMES = {"1": "1  Động lực nghiên cứu", "2": "2  Đóng góp", "3": "3  Giới thiệu bài toán", "4": "4  Phương pháp Fox", "5": "5  Thiết lập thực nghiệm", "6": "6  Kết quả thực nghiệm", "7": "7  Kết luận"}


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
# paper flow: motivation, contributions, preliminary, method by research question, setup, results, conclusion
# --------------------------------------------------------------------------- #
EB1, EB2, EB3, EB4, EB5, EB6, EB7 = ("1 · ĐỘNG LỰC NGHIÊN CỨU", "2 · ĐÓNG GÓP", "3 · GIỚI THIỆU BÀI TOÁN", "4 · PHƯƠNG PHÁP FOX",
                                     "5 · THIẾT LẬP THỰC NGHIỆM", "6 · KẾT QUẢ THỰC NGHIỆM", "7 · KẾT LUẬN")


def lefty(rows):
    """Left-align the text columns of a table given as lists of str (header row untouched)."""
    return [rows[0]] + [[r[0]] + [(c, {"align": PP_ALIGN.LEFT, "bold": False}) for c in r[1:]] for r in rows[1:]]


def _fit_size(items, w, h, lo, hi=30):
    """Largest font size in [lo, hi] at which the bullets (estimated for Times) still fit in a w x h box."""
    texts = [t if isinstance(t, str) else "".join(r[0] for r in t) for t in items]
    best = lo
    for size in range(lo, hi + 1):
        chars_per_line = max(8, (w - 0.45) * 72 / (size * 0.43))
        lines = sum(-(-len(t) // int(chars_per_line)) for t in texts)
        height = (lines * size * 1.2 + len(texts) * 9) / 72
        if height <= h:
            best = size
    return best


def text_card(s, x, y, w, h, items, size=18, title=None):
    """A shaded card with short bullets. The font grows until the text fills the card, and the text block is
    centred vertically, so a card is never half empty."""
    add_card(s, x, y, w, h, STRIP)
    pad = 0.12
    top = y + pad
    if title:
        tsz = min(30 if w > 6 else 22, max(size + 2, _fit_size([title], w - 0.4, 0.6, size + 2, 30)))
        tsz = min(tsz, int((w - 0.4) * 72 / (len(title) * 0.5)))
        add_text(s, x + 0.2, top, w - 0.4, 0.55, [title], size=tsz, bold=True, color=BLUE, after=0)
        top += 0.55
    avail = y + h - top - pad
    fs = _fit_size(items, w - 0.4, avail * 0.97, size)
    add_text(s, x + 0.2, top, w - 0.4, avail, items, size=fs, color=NAVY, bullet=True, after=9, anchor=MSO_ANCHOR.MIDDLE)


def formula_stack(s, items, x=0.89, y=1.85, w=7.5, gap=0.1):
    """Formulas with a one-line label above each; returns the y below the last one."""
    for name, lab, sc in items:
        if lab:
            add_text(s, x, y, w, 0.34, [lab], size=18, bold=True, color=BLUE, after=0)
            y += 0.34
        y += formula(s, name, x, y, w, scale=sc, align="center") + gap
    return y


# =========================== 1. ĐỘNG LỰC NGHIÊN CỨU =====================================================
s = new_slide(EB1, "1.1 Ảo giác đối tượng trong LVLM",
              "LVLM suy luận đa phương thức rất tốt nhưng hay nêu vật thể không có trong ảnh. Hình bên phải: ví dụ POPE, baseline trả lời Yes cho vật thể không tồn tại.")
add_pic(s, panel("theory_hallucination"), 0.89, 1.8, 7.0, 3.0, "Ảo giác đối tượng: vật thể được nêu ra nhưng không có trong ảnh")
text_card(s, 0.89, 4.9, 7.0, 2.0, [
    "Ảo giác đối tượng (object hallucination): LVLM nêu vật thể không có trong ảnh",
    "Nặng ở lĩnh vực an toàn cao (ảnh y khoa, AI hiện thân): một token sai cũng có thể gây thất bại",
    "Hình bên: với câu hỏi “Có X trong ảnh không?”, baseline trả lời Yes dù không có"], size=16)
add_pic(s, figpath(11), 8.15, 1.85, 4.3, 4.65, "Ví dụ POPE: baseline trả lời Yes cho vật thể không tồn tại, Fox trả lời No")
caption(s, 8.15, 6.5, 4.3, "Nguồn: paper, Figure 11 (đỏ: ảo giác)", size=15)

s = new_slide(EB1, "1.2 Giả định của các nghiên cứu gần đây",
              "Hai hướng giảm ảo giác. Hầu hết cùng chung một tiền đề, attention intensity assumption, nên cách sửa là tăng chú ý vào ảnh hoặc triệt prior ngôn ngữ.")
add_pic(s, panel("theory_assumption"), 0.89, 1.8, 11.56, 2.9, "Giả định cường độ chú ý và hai cách sửa phổ biến")
text_card(s, 0.89, 4.85, 5.6, 2.05, [
    "Alignment lúc training: hiệu quả nhưng tốn chi phí huấn luyện lại",
    "Can thiệp lúc inference: không huấn luyện lại, dùng với nhiều mô hình"], size=16, title="Hai hướng giảm ảo giác")
text_card(s, 6.75, 4.85, 5.7, 2.05, [
    "Tiền đề chung (attention intensity assumption): ảo giác do thiếu chú ý thị giác",
    "Sửa bằng cách tăng chú ý ảnh (PAI) hoặc triệt prior ngôn ngữ (VCD, ICD, OPERA)"], size=16, title="Giả định mà paper nghi vấn")

fig_slide(EB1, "1.3 Phản chứng: cường độ chú ý", panel("fig_01a"), "m_V,tail của mẫu đúng và mẫu ảo giác",
          "Nguồn: paper, Figure 1(a)", ["m_V,tail: tổng trọng số attention dành cho các token ảnh (chú ý thị giác toàn cục)",
          "So hai nhóm: trả lời đúng (Faithful) và ảo giác (Hallucinated)", "Hai phân bố chồng lên nhau, không khác biệt có ý nghĩa thống kê",
          "Vậy lượng chú ý vào ảnh không phải thứ quyết định ảo giác; cần xem dự đoán được định tuyến đi đâu"],
          "Paper kiểm tra thêm với hai cửa sổ tính (tail = 32 và tail = 1), kết quả như nhau (phụ lục).", fw=6.6)

fig_slide(EB1, "1.4 Đường tắt ở system prompt", panel("fig_01b"), "Xác suất chú ý theo vị trí token tại bước quyết định",
          "Nguồn: paper, Figure 1(b)", ["Đồ thị: xác suất chú ý theo vị trí token tại bước sinh quyết định",
          "Có đỉnh cao ở các token của system prompt: đường tắt bệnh lý",
          "Tăng chú ý thị giác toàn cục (global boost, như PAI) không làm đỉnh này biến mất",
          "Prior ngôn ngữ trong system prompt chi phối đầu ra và bỏ qua bằng chứng thị giác"],
          "Đường tắt (pathological shortcut): prior ngôn ngữ bỏ qua visual grounding.", fw=7.0)

# =========================== 2. ĐÓNG GÓP ================================================================
s = new_slide(EB2, "2.1 Đóng góp của paper",
              "Từ động lực: không phải thiếu chú ý mà là lệch cấu trúc. Hình trên: baseline tăng chú ý thô trên mọi head, Fox can thiệp thưa vào các head rủi ro. Ba đóng góp bên dưới.")
add_pic(s, panel("fig_01c"), 0.89, 1.8, 11.56, 2.2, "Tăng chú ý thô so với can thiệp thưa vào các risky mediator")
caption(s, 0.89, 4.0, 11.56, "Nguồn: paper, Figure 1(c): tăng chú ý thô trên mọi layer (trái) so với can thiệp thưa, phẫu thuật vào các risky mediator (phải)", size=15)
for k, (head, body) in enumerate((("① Góc nhìn mới", "Ảo giác là lệch cấu trúc động: các head thưa (risky mediator) tách khỏi đầu vào thị giác tại các bước quyết định"),
                                  ("② Framework Fox", "Inference-time, dựa trên mô hình nhân quả: entropy probe định vị head rủi ro, do-operator cắt đường tắt"),
                                  ("③ Thực nghiệm", "Vượt baseline, cải thiện 22,9% trên CHAIR, giảm ảo giác mà vẫn giữ độ phong phú mô tả"))):
    x = 0.89 + k * 3.92
    text_card(s, x, 4.55, 3.72, 2.35, [body], size=15, title=head)

# =========================== 3. GIỚI THIỆU BÀI TOÁN (PRELIMINARY) =======================================
s = new_slide(EB3, "3.1 Bài toán: đầu vào và token",
              "Khái niệm đầu tiên: token. Ảnh cũng được đổi thành token. Đầu vào X gồm system prompt, token ảnh, câu hỏi. Mô hình đọc cả chuỗi rồi sinh từng token.")
add_pic(s, panel("theory_tokens"), 0.89, 1.8, 11.56, 2.0, "Đầu vào X gồm system prompt, token ảnh và token văn bản, rồi token y_t được sinh ra")
formula(s, "f_input", 0.89, 3.85, 11.56, scale=1.2, align="center")
text_card(s, 0.89, 4.5, 11.56, 2.45, [
    "Token: đơn vị nhỏ nhất mô hình xử lý (một mảnh chữ, hoặc một mảnh ảnh sau bộ mã hoá thị giác; LLaVA-1.5 dùng 576 token ảnh)",
    "Đầu vào gồm ba phần: chỉ dẫn hệ thống (system prompt, ví dụ “You are a helpful assistant”), ảnh, và câu hỏi cùng lịch sử văn bản",
    "Mô hình đọc cả chuỗi rồi sinh từng token trả lời"], size=16)

s = new_slide(EB3, "3.2 Logit, softmax và sinh văn bản",
              "Logit là điểm thô. Softmax đổi thành xác suất. Sinh tự hồi quy: rút một token theo xác suất, thêm vào chuỗi, lặp lại. Ví dụ ba từ car, bus, truck.")
add_pic(s, panel("theory_softmax"), 0.89, 1.85, 7.3, 3.2, "Logit của ba từ ứng viên và xác suất sau softmax")
formula(s, "f_softmax", 0.89, 5.2, 7.3, scale=1.2, align="center")
formula(s, "f_decode", 0.89, 6.0, 7.3, scale=1.0, align="center")
text_card(s, 8.45, 1.85, 4.0, 5.0, [
    "Logit: điểm thô mô hình gán cho mỗi từ ứng viên",
    "Softmax đổi các điểm thành xác suất, tổng bằng 1",
    "Sinh tự hồi quy: chọn một token theo xác suất, thêm vào chuỗi, rồi lặp lại",
    "Paper dùng nucleus sampling (p = 0,9, T = 1,0): chỉ rút trong nhóm token đầu có tổng xác suất 0,9"], size=16)

s = new_slide(EB3, "3.3 Attention và attention head",
              "Attention: token hiện tại nhìn lại các token trước với trọng số tổng bằng 1. Mỗi layer có nhiều head. Can thiệp của Fox điều chỉnh trực tiếp logit L của attention, trước bước softmax.")
add_pic(s, panel("theory_attention_row"), 0.89, 1.85, 6.6, 3.4, "Một hàng attention trên sáu token")
formula(s, "f_attention", 0.89, 5.4, 6.6, scale=1.0, align="center")
text_card(s, 7.75, 1.85, 4.7, 5.0, [
    "Mỗi token nhìn lại các token trước nó với trọng số A, tổng bằng 1",
    "Logit L = QKᵀ/√d_k đo độ liên quan, softmax đổi thành A",
    "Mỗi layer có nhiều head, mỗi head chú ý theo kiểu riêng; (l, h) là head h ở layer l",
    "Ví dụ: head này dành 50% chú ý cho system prompt",
    "Fox điều chỉnh trực tiếp L, trước bước chuẩn hoá"], size=16)

s = new_slide(EB3, "3.4 Công cụ toán: entropy",
              "Entropy thấp khi tập trung, cao khi dàn đều. Fox dùng entropy của chú ý trên token ảnh để tìm head không bám được chỗ nào trong ảnh.")
add_pic(s, panel("theory_entropy"), 0.89, 1.85, 7.0, 3.0, "Entropy của chú ý tập trung và chú ý dàn đều")
formula(s, "f_entropy", 0.89, 5.0, 7.0, scale=1.3, align="center")
text_card(s, 8.15, 1.85, 4.3, 5.0, [
    "Entropy đo độ phân tán: thấp khi tập trung vào một chỗ, cao khi dàn đều (tối đa ln N)",
    "Ví dụ 4 token ảnh: (0,7; 0,1; 0,1; 0,1) cho 0,94; dàn đều cho 1,39",
    "Fox dùng entropy của chú ý trên token ảnh (H_vis) để tìm head không bám được vùng nào của ảnh"], size=17)

s = new_slide(EB3, "3.5 Công cụ toán: JSD",
              "JSD là viết tắt của Jensen-Shannon Divergence. Xây từ KL divergence nhưng đối xứng và hữu hạn. Hai phân phối giống nhau thì JSD bằng 0, càng khác thì càng lớn. Trong Fox: so P_obs với P_do trên tập ứng viên, d_t làm cổng chọn hệ số hợp nhất.")
add_pic(s, panel("theory_jsd"), 0.89, 1.85, 7.3, 3.1, "JSD giữa hai phân phối token: bất đồng và đồng thuận")
formula(s, "f_jsd", 0.89, 5.05, 7.3, scale=1.25, align="center")
add_text(s, 0.89, 5.85, 7.3, 0.9, ["M = (P + Q)/2;   KL(P ‖ Q) = Σ P_i ln(P_i / Q_i)"], size=17, color=INK, after=0, align=PP_ALIGN.CENTER)
text_card(s, 8.45, 1.85, 4.0, 5.0, [
    "JSD = Jensen–Shannon Divergence: đo hai phân phối khác nhau bao nhiêu",
    "Đối xứng, luôn hữu hạn (KL thì không); bằng 0 khi P = Q, càng khác càng lớn",
    "Ví dụ: (0,9; 0,1) với (0,1; 0,9) cho 0,37; (0,6; 0,4) với (0,5; 0,5) cho 0,01",
    "Trong Fox: so P_obs với P_do; d_t là độ bất đồng, quyết định hệ số hợp nhất"], size=16)

s = new_slide(EB3, "3.6 Quan sát và can thiệp trong Fox",
              "Trong Fox, quan sát nghĩa là mô hình chạy bình thường, ra phân phối P_obs. Can thiệp do(H_R) nghĩa là ép các head rủi ro về nhiễu nền (bằng bão hoà logit) rồi chạy lại, ra phân phối P_do. Mỗi bước sinh đều tính cả hai. Mediator là attention head: thông tin từ system prompt và ảnh đi qua head để tới token đầu ra.")
add_pic(s, panel("theory_causal_fox"), 0.89, 1.8, 7.3, 3.2, "Quan sát: đường tắt từ system prompt qua head rủi ro đang chạy. Can thiệp: ép head rủi ro về nhiễu nền")
formula_stack(s, [("f_pobs", "", 1.4), ("f_pdo", "", 1.15)], x=0.89, y=5.0, w=7.3, gap=0.15)
text_card(s, 8.45, 1.85, 4.0, 5.0, [
    "Mediator: các attention head, nơi thông tin từ system prompt và ảnh đi qua để tới token đầu ra",
    "Quan sát: mô hình chạy bình thường, mọi head hoạt động, ra P_obs",
    "Can thiệp do(H_R): ép các head rủi ro về nhiễu nền, đường tắt từ system prompt bị cắt, ra P_do",
    "Fox tính cả hai ở mỗi bước rồi hoà trộn"], size=17)

s = new_slide(EB3, "3.7 Mô hình nhân quả của giải mã",
              "Các attention head tại các bước quyết định là mediator. H_S ổn định, bám thị giác; H_R rủi ro, bám prior của system prompt. do(H_R) cắt đường tắt; đầu ra hoà P_obs và P_do.")
add_pic(s, figpath(2), 0.89, 1.8, 11.56, 2.8, "Mô hình nhân quả của quá trình giải mã: quan sát và can thiệp")
text_card(s, 0.89, 4.7, 11.56, 2.2, [
    "Các attention head tại các bước quyết định là mediator: thông tin từ đầu vào đi qua chúng để tới token đầu ra",
    "H_S (stable) bám bằng chứng thị giác; H_R (risky) tách khỏi thị giác, bám prior của system prompt, tạo đường tắt X_sys → H_R → Y_t",
    "Can thiệp do(H_R) cắt đường tắt; đầu ra cuối hoà phân phối quan sát P_obs và phân phối can thiệp P_do"], size=16)

# =========================== 4. PHƯƠNG PHÁP FOX (chi tiết nhất) =========================================
s = new_slide(EB4, "4.1 Ba câu hỏi nghiên cứu",
              "Toàn bộ phương pháp được dẫn dắt bởi ba câu hỏi: chẩn đoán, can thiệp, phối hợp. Mỗi câu hỏi kèm một insight và một công thức.")
for k, (head, q, ins) in enumerate((("RQ1 · Chẩn đoán", "Với multi-head attention dày đặc, làm thế nào xác định không giám sát những attention head đang tạo điều kiện cho đường tắt X_sys → H_R → Y_t?", "Insight I: ảo giác là lệch cấu trúc động, cần định vị theo hai trục: thời gian và không gian"),
                                    ("RQ2 · Can thiệp", "Làm thế nào chặn một cách vật lý đường tắt bệnh lý mà không làm thay đổi các tham số cố định của mô hình?", "Insight II: can thiệp phẫu thuật, cắt shortcut nhưng giữ năng lực lập luận cấu trúc"),
                                    ("RQ3 · Phối hợp", "Làm thế nào đưa bằng chứng can thiệp vào để sửa ảo giác mà không làm xáo trộn sự ổn định ngôn ngữ toàn cục?", "Insight III: hiệu chỉnh tín hiệu can thiệp theo mức phù hợp với phân phối quan sát"))):
    x = 0.89 + k * 3.92
    text_card(s, x, 1.9, 3.72, 5.0, [q, ins], size=16, title=head)

s = new_slide(EB4, "4.2 RQ1: Insight I và trục thời gian",
              "Hallucination là lệch cấu trúc động, không phải thiếu tín hiệu đồng đều. Định vị theo hai trục: bước nào (thời gian) và head nào (không gian). Hai mỏ neo thời gian: x_last và y_(t-1).")
text_card(s, 0.89, 1.9, 11.56, 1.45, [
    "Insight I: sự sụp đổ của visual grounding tập trung tại những node cụ thể, nơi mô hình tổng hợp ngữ cảnh đa phương thức để cập nhật trạng thái nội tại; vì vậy phải định vị theo hai trục"], size=17)
for k, (head, body) in enumerate((("x_last: cái “bắt tay” đa phương thức", "Token cuối của chuỗi prefix X. Là node cuối của quá trình tích hợp đa phương thức, nén ngữ cảnh thị giác và ngôn ngữ thành hidden state ban đầu. Nếu ở đây không bám được ảnh thì quỹ đạo sinh bị khởi tạo sai."),
                                  ("y_(t−1): mỏ neo tự hồi quy", "Token đứng ngay trước dự đoán hiện tại y_t. Là nút cha nhân quả gần nhất, nên nhạy nhất với sự thống trị tức thời của prior do các head thiên về ngôn ngữ gây ra khi sinh."))):
    x = 0.89 + k * 5.9
    text_card(s, x, 3.55, 5.66, 3.35, [body], size=17, title=head)

s = new_slide(EB4, "4.3 RQ1: trục không gian (m_sys)",
              "Chia các chỉ số key thành system, ảnh, văn bản. m_sys: tại các bước quyết định Q, head dành bao nhiêu chú ý cho system prompt. Ví dụ hàng attention: 0,50.")
formula_stack(s, [("f_msys", "m_sys: mức kích hoạt đường prior", 1.5)], w=7.5, y=2.0)
add_pic(s, panel("theory_attention_row"), 0.89, 3.7, 7.5, 3.2, "Một hàng attention trên sáu token: 50% vào system prompt")
text_card(s, 8.65, 1.85, 3.8, 5.0, [
    "Chia các chỉ số key thành ba nhóm: I_sys (system), I_vis (ảnh), I_txt (văn bản)",
    "m_sys: lấy trung bình trên các bước quyết định Q, tổng chú ý dành cho I_sys",
    "m_sys cao: head dựa nhiều vào system prompt, tức đường prior đang hoạt động",
    "Ví dụ ở hình: m_sys = 0,50"], size=16)

s = new_slide(EB4, "4.4 RQ1: độ bất định thị giác (entropy)",
              "Shortcut chỉ được xác nhận khi dựa prior xảy ra cùng lúc với sụp đổ độ tin cậy thị giác. Chuẩn hoá chú ý chỉ trên token ảnh rồi tính entropy: cao nghĩa là phân tán.")
formula_stack(s, [("f_ahat", "Chuẩn hoá lại chỉ trên token ảnh", 1.15), ("f_hvis", "H_vis: entropy trung bình trên các bước quyết định", 1.2)], w=7.5, y=1.9, gap=0.2)
text_card(s, 0.89, 5.0, 7.5, 1.9, [
    "Ví dụ: hàng (0,50; 0,10; 0,20; 0,10; 0,05; 0,05), phần ảnh (0,20; 0,10; 0,05; 0,05) chuẩn hoá thành (0,5; 0,25; 0,125; 0,125), entropy ≈ 1,21"], size=15)
text_card(s, 8.65, 1.85, 3.8, 5.0, [
    "Chuẩn hoá lại chỉ trên token ảnh để đo riêng đường thị giác X_vis → H",
    "H_vis cao: attention phân tán, head không trích được bằng chứng có căn cứ",
    "H_vis thấp: head bám vào một vùng ảnh cụ thể"], size=16)

s = new_slide(EB4, "4.5 RQ1: điểm rủi ro kết hợp",
              "Mediator rủi ro thoả đồng thời hai điều kiện: đường prior đang hoạt động (m_sys cao) và độ bất định thị giác cao (H_vis cao). Tích hai đại lượng là bộ lọc hội.")
formula_stack(s, [("f_S", "S: điểm rủi ro kết hợp của head (l, h)", 1.8)], w=7.5, y=2.0)
text_card(s, 0.89, 3.7, 7.5, 3.2, [
    "H_R: node tạo điều kiện cho shortcut, thoả cả hai: H_vis cao và m_sys hoạt động",
    "Dạng nhân là bộ lọc hội: chỉ chọn head mà sụp đổ thị giác đi cùng thống trị của language prior",
    "Tránh phạt quá mức các head vẫn bám tốt vào thị giác; điểm dễ chuyển giữa các backbone có thang attention khác nhau"], size=16)
text_card(s, 8.65, 1.85, 3.8, 5.0, [
    "Chọn các head có S cao nhất: giữ k = 0,45 head mỗi layer ở LLaVA-1.5",
    "Chỉ ở các layer sớm đến giữa (paper nêu 2–13)",
    "Không cần nhãn: định vị không giám sát"], size=16)

s = new_slide(EB4, "4.6 RQ1: kiểm chứng điểm rủi ro",
              "Kiểm tra thực nghiệm cho bước chẩn đoán: S tách mẫu ảo giác khỏi mẫu đúng (AUC 0,818). AUC: 0,5 là đoán ngẫu nhiên, 1 là tách hoàn hảo.")
add_pic(s, panel("fig_03a"), 0.89, 1.85, 5.6, 3.3, "ROC của điểm rủi ro S")
caption(s, 0.89, 5.15, 5.6, "ROC của S: AUC = 0,818 (0,5 = đoán ngẫu nhiên)", size=15)
add_pic(s, panel("fig_03b"), 6.85, 1.85, 5.6, 3.3, "Phân bố điểm rủi ro S")
caption(s, 6.85, 5.15, 5.6, "Mẫu ảo giác (cam) lệch về S cao", size=15)
text_card(s, 0.89, 5.6, 11.56, 1.3, ["Mẫu ảo giác có S cao: head vừa dựa vào system prompt, vừa mất bám thị giác. Đây là bằng chứng rằng S định vị đúng cơ chế ảo giác"], size=17)

s = new_slide(EB4, "4.7 RQ2: can thiệp bằng bão hoà logit",
              "Hiện thực do-operator bằng bão hoà logit số học: với head thuộc H_R tại các bước quyết định, trừ hằng số lớn γ khỏi logit rồi chiếu về dtype. Các head khác giữ nguyên.")
formula_stack(s, [("f_inter", "Sửa attention logit của head rủi ro", 1.15), ("f_Atilde", "Attention sau can thiệp", 1.15)], w=7.5, y=1.9, gap=0.25)
text_card(s, 0.89, 4.7, 7.5, 2.2, [
    "Insight II: can thiệp phẫu thuật, cắt đường tắt do prior dẫn dắt nhưng vẫn giữ năng lực lập luận cấu trúc",
    "Khác cắt tỉa thô: không gây dịch chuyển phân phối đi kèm"], size=16)
text_card(s, 8.65, 1.85, 3.8, 5.0, [
    "Với mỗi (l, h) thuộc H_R tại các bước quyết định: trừ hằng số lớn γ khỏi logit, rồi chiếu về dtype của mô hình",
    "Các head khác giữ nguyên; không huấn luyện lại",
    "Lưu ý: softmax bất biến theo phép dịch khi tính chính xác; hiệu ứng dựa vào số học hữu hạn (phụ lục)"], size=15)

s = new_slide(EB4, "4.8 RQ2: cơ sở nhân quả của can thiệp",
              "Hai mục tiêu theo paper: triệt đường tắt (e^(x−γ) tiến tới machine epsilon, làm mịn biến thiên nhỏ mã hoá prior giả) và giữ neo cấu trúc (đỉnh attention đủ mạnh vẫn sống sót). Hình: một head rủi ro trước và sau can thiệp. Trái: chú ý rơi vào system prompt và văn bản. Phải: entropy của chú ý lên ảnh. Paper chỉ dùng phần văn bản để minh hoạ sự phân phối lại, không dùng để chấm điểm rủi ro.")
add_pic(s, panel("fig_15_redraw"), 0.89, 1.85, 7.0, 4.9, "Khối lượng chú ý vào system prompt và văn bản, và entropy chú ý lên ảnh, của một head rủi ro trước và sau can thiệp")
text_card(s, 8.15, 1.85, 4.3, 5.0, [
    "Ví dụ một head rủi ro (Layer 2, Head 23): chú ý vào system prompt giảm từ 84,05% xuống 7,39%",
    "Chú ý được phân phối lại sang ngữ cảnh văn bản (câu hỏi), và entropy chú ý lên ảnh giảm 4,36 → 2,76: chú ý lên ảnh tập trung hơn",
    "Paper nêu: e^(x−γ) tiến tới machine epsilon, làm mịn biến thiên nhỏ mã hoá prior giả; đỉnh attention đủ mạnh vẫn sống sót"], size=15)

s = new_slide(EB4, "4.9 RQ3: tập ứng viên và JSD cắt ngắn",
              "Mỗi bước có hai phân phối P_obs và P_do. Đo bất đồng bằng JSD trên tập ứng viên đã cắt đuôi (tránh nhiễu từ token xác suất thấp).")
formula_stack(s, [("f_Vt", "Tập ứng viên: token có xác suất đủ lớn", 1.2), ("f_dt", "d_t: độ bất đồng giữa nhánh quan sát và nhánh can thiệp", 1.2)], w=7.5, y=1.9, gap=0.3)
text_card(s, 0.89, 4.7, 7.5, 2.2, [
    "Insight III: hiệu chỉnh tín hiệu can thiệp theo mức phù hợp với đa tạp quan sát",
    "d_t định lượng độ nhạy của dự đoán với shortcut bệnh lý"], size=16)
text_card(s, 8.65, 1.85, 3.8, 5.0, [
    "P_obs: mỏ neo quan sát; P_do: ứng viên can thiệp",
    "Cắt từ vựng về V_t (ngưỡng β) để bỏ nhiễu ở phần đuôi xác suất thấp",
    "JSD lớn: hai nhánh bất đồng; nhỏ: đồng thuận"], size=16)

s = new_slide(EB4, "4.10 RQ3: hợp nhất có cổng xung đột",
              "z_final = z_obs + λ_t z_do. Đồng thuận: λ_t = α khuếch đại bằng chứng. Bất đồng: λ_t = d_t, hiệu chỉnh thận trọng để giữ độ trôi chảy. Rồi softmax để sinh token như bình thường.")
formula_stack(s, [("f_lambda", "λ_t: hệ số hợp nhất theo độ xung đột", 1.2), ("f_zfinal", "Logit cuối, rồi softmax để sinh token", 1.2)], w=7.5, y=1.9, gap=0.3)
text_card(s, 0.89, 4.75, 7.5, 2.15, [
    "Mặc định α = 2, β = 0,1, τ_JS = 0,2",
    "Đồng thuận (d_t < τ_JS): khuếch đại nhánh can thiệp với hệ số cố định α để củng cố bằng chứng có căn cứ"], size=16)
text_card(s, 8.65, 1.85, 3.8, 5.0, [
    "Bất đồng (d_t ≥ τ_JS): λ_t = d_t, hiệu chỉnh thận trọng, neo vào sự ổn định của P_obs",
    "Token cuối y_t lấy từ softmax(z_final)",
    "Cân bằng giữa độ trung thực can thiệp và độ trôi chảy ngôn ngữ"], size=16)

s = new_slide(EB4, "4.11 Tổng quan framework Fox",
              "Ba bước: chẩn đoán (RQ1), can thiệp (RQ2), hợp nhất (RQ3). Đọc ba khối từ trái sang phải.")
add_pic(s, figpath(4), 0.89, 1.85, 11.56, 3.3, "Tổng quan Fox: chẩn đoán, can thiệp, giải mã thích ứng")
for k, (head, body) in enumerate((("① Chẩn đoán (RQ1)", "Giao các bước quyết định với phép đo hội m_sys và H_vis để tìm risky mediator H_R"),
                                  ("② Can thiệp (RQ2)", "Thực thi do-operator bằng bão hoà logit để cắt đường tắt"),
                                  ("③ Hợp nhất (RQ3)", "Hoà P_obs và P_do bằng cổng JSD, rồi softmax để sinh token"))):
    x = 0.89 + k * 3.92
    text_card(s, x, 5.3, 3.72, 1.6, [body], size=15, title=head)

# =========================== 5. THIẾT LẬP THỰC NGHIỆM ===================================================
s = new_slide(EB5, "5.1 Mô hình và baseline được so sánh",
              "Ba LVLM chính, năm baseline inference-time, cùng một chiến lược giải mã. Mọi thí nghiệm của paper chạy trên A100.")
rows = [["Thành phần", "Nội dung"],
        ["LVLM", "LLaVA-1.5, InstructBLIP, Shikra; thêm Qwen3-VL-8B và InternVL3-8B để kiểm tra khả năng tổng quát hoá"],
        ["Baseline", "VCD, ICD: contrastive decoding, phạt language prior · OPERA: phạt sự tin cậy quá mức · SID · CausalMM: phân tích nhân quả bằng phản thực ở đầu vào"],
        ["Giải mã", "Nucleus sampling p = 0,9, T = 1,0 cho mọi phương pháp (OPERA dùng beam search)"],
        ["Fox", "α = 2, β = 0,1; (k, τ_JS) = (0,45; 0,2) cho LLaVA-1.5, (0,4; 0,2) cho InstructBLIP và Shikra"],
        ["Phần cứng", "GPU NVIDIA A100 (nhóm chạy lại trên Kaggle 2×T4, nên mức tuyệt đối có thể khác)"]]
add_table(s, 0.89, 1.9, 11.56, [2.0, 9.56], lefty(rows), size=17, row_h=0.8, name="Mô hình và baseline")

s = new_slide(EB5, "5.2 Benchmark và độ đo",
              "POPE: hỏi có hay không về từng vật thể. CHAIR: đếm vật thể bịa trong caption. MME: điểm tri giác theo tập con. GPT-4V: giám khảo cho văn bản mở. MMBench, MathVista: kiểm tra năng lực chung.")
rows = [["Benchmark", "Đo cái gì", "Cách đo"],
        ["POPE", "Mô hình có bịa sự tồn tại của vật thể không: hỏi “Có X trong ảnh không?”, trả lời Yes/No", "Accuracy và F1 (cao hơn là tốt hơn); ba split Random, Popular, Adversarial, Adversarial khó nhất vì chọn vật thể hay đi kèm vật thể có trong ảnh"],
        ["CHAIR", "Ảo giác khi mô tả ảnh dài (captioning) trên ảnh COCO", "CHAIR_S: tỉ lệ caption có vật thể bịa; CHAIR_I: tỉ lệ vật thể bịa trên vật thể được nêu (thấp hơn là tốt hơn)"],
        ["MME", "Khả năng tri giác: mỗi ảnh có hai câu hỏi Yes/No gần giống nhau, đáp án một Yes một No; xét các tập con Existence, Count, Position, Color", "Accuracy (đúng từng câu) và Accuracy+ (đúng cả hai câu của ảnh); điểm MME = Accuracy + Accuracy+ (cao hơn là tốt hơn)"],
        ["GPT-4V (riêng, bổ sung)", "Chất lượng mô tả ảnh dài: 50 ảnh COCO val2014, GPT-4V đóng vai giám khảo (không phải MME)", "Accuracy (đúng sự thật) và Detailedness (độ chi tiết)"],
        ["MMBench, MathVista", "Kiểm tra Fox không làm hỏng khả năng suy luận chung", "Accuracy; so với Sampling"]]
add_table(s, 0.89, 1.8, 11.56, [2.0, 4.3, 5.26], lefty(rows), size=12, row_h=0.8, name="Benchmark và độ đo")

s = new_slide(EB5, "5.3 Cách tính POPE và CHAIR",
              "POPE: ảnh và câu hỏi về một vật thể, trả lời Yes hoặc No; tính Accuracy và F1. CHAIR_S: tỉ lệ caption có vật thể bịa. CHAIR_I: tỉ lệ vật thể bịa. CHAIR thấp hơn là tốt hơn.")
add_text(s, 0.89, 1.85, 5.6, 0.4, ["POPE: trả lời có hoặc không"], size=20, bold=True, color=BLUE, after=0)
formula_stack(s, [("f_pope_io", "", 1.3), ("f_pope_q", "", 1.3), ("f_pope_acc", "", 1.2)], w=5.7, y=2.4, gap=0.3)
add_text(s, 6.95, 1.85, 5.5, 0.4, ["CHAIR: mô tả ảnh"], size=20, bold=True, color=BLUE, after=0)
formula_stack(s, [("f_chair_s", "", 1.0), ("f_chair_i", "", 1.0)], x=6.95, w=5.5, y=2.4, gap=0.4)
text_card(s, 0.89, 5.6, 11.56, 1.3, [
    "POPE: P và R là precision và recall của câu trả lời Yes. CHAIR: vật thể được so với nhãn của ảnh COCO; thấp hơn là ít ảo giác hơn"], size=16)

# =========================== 6. KẾT QUẢ THỰC NGHIỆM ======================================================
def ms_rows(bb, bench, mock=False):
    """Paper | Ours rows with mean, std and seed count from our runs. mock=True fills a cell we have not run with the
    paper's number marked * (a placeholder to judge the layout, not a result of ours)."""
    rows = []
    for m in P.METHODS:
        lab = P.LABEL[m] if m != "fox" else "Fox"
        if bench == "pope":
            pairs = [(P.T1[bb][m][i], P.with_std(P.ours_pope, bb, m, P.SPLITS[i], "acc")) for i in range(3)]
        elif bench == "chair":
            pairs = [(P.T2[bb][m][i], P.with_std(P.ours_chair, bb, m, k)) for i, k in enumerate(("cs", "ci"))]
        else:
            pairs = ([(P.T1[bb][m][i], P.with_std(P.ours_pope, bb, m, P.SPLITS[i], "acc")) for i in range(3)]
                     + [(P.T2[bb][m][i], P.with_std(P.ours_chair, bb, m, k)) for i, k in enumerate(("cs", "ci"))])
        if mock:
            pairs = [(pv, o if o is not None or pv is None else ("mock", pv)) for pv, o in pairs]
        rows.append((lab, pairs))
    return rows


SEED_NOTE = "Ours: trung bình ± độ lệch chuẩn qua các seed (n = số seed); “–”: nhóm chưa chạy phương pháp này."

s = new_slide(EB6, "6.1 Kết quả POPE trên LLaVA-1.5",
              "Fox đạt Accuracy 81,93% ở Adversarial, split khó nhất. Mỗi ô: số của paper (xám) và số nhóm tự chạy lại (Ours, trung bình ± độ lệch chuẩn, n là số seed). Adversarial chạy 10 seed, Random và Popular chạy 3 seed.")
pe_table(s, ["Random", "Popular", "Adversarial"], ms_rows(P.LLAVA, "pope"), 1.0, first_w=1.6, size=12, row_h=0.42, name="POPE LLaVA-1.5", show_n=True, ours_share=0.62)
text_card(s, 0.89, 5.7, 11.56, 1.25, [
    "Fox cao nhất ở Adversarial (81,93), split chứa nhiều bẫy ngôn ngữ nhất",
    "Fox − Sampling ở Adversarial: paper +5,16, Ours +5,03 (10 seed). " + SEED_NOTE], size=15)

s = new_slide(EB6, "6.2 Kết quả CHAIR trên LLaVA-1.5",
              "CHAIR_S và CHAIR_I càng thấp càng tốt. Fox thấp nhất trên mọi backbone trong paper; giảm CHAIR_I tương đối 16,2% (LLaVA-1.5) và 29,1% (InstructBLIP) so với SID. Tập 500 ảnh COCO của paper không nêu tên nên mức tuyệt đối của CHAIR không so được (bất khả thi tái lập).")
pe_table(s, ["CHAIR_S", "CHAIR_I"], ms_rows(P.LLAVA, "chair"), 2.0, first_w=2.0, size=13, row_h=0.4, name="CHAIR LLaVA-1.5", show_n=True, ours_share=0.62)
text_card(s, 0.89, 5.6, 11.56, 1.35, [
    "Fox thấp nhất: CHAIR_S 46,40, CHAIR_I 12,90; CHAIR_I giảm 16,2% / 29,1% so với SID",
    "Mức tuyệt đối của CHAIR không so được: paper không nêu tập 500 ảnh COCO val2014 (bất khả thi tái lập)"], size=15)

for idx, (bb, name_, note) in enumerate(((P.IBLIP, "InstructBLIP", "Ours chạy 4 phương pháp (Sampling, VCD, ICD, Fox) trên 3 seed; τ_JS = 0,2"),
                                         (P.SHIKRA, "Shikra", "Ours chạy 2 phương pháp (Sampling, Fox) trên 3 seed, giao thức 10 token"))):
    s = new_slide(EB6, f"6.{3 + idx} Kết quả trên {name_}",
                  f"Kết quả POPE (accuracy ba split) và CHAIR trên {name_}. Mỗi ô: paper (xám) và Ours (trung bình ± độ lệch chuẩn qua 3 seed). {note}.")
    pe_table(s, ["POPE Ran", "POPE Pop", "POPE Adv", "CHAIR_S", "CHAIR_I"], ms_rows(bb, "both", mock=True), 1.0, first_w=1.5, size=11, row_h=0.45,
             name=f"{name_} POPE và CHAIR", show_n=False, ours_share=0.6)
    text_card(s, 0.89, 5.65, 11.56, 1.3, [note + ". " + SEED_NOTE.replace("(n = số seed)", "(n = 3)"),
                                          "* Chưa chạy: tạm điền số của paper để xem bố cục (mock), sẽ thay bằng số chạy thật"], size=14)

s = new_slide(EB6, "6.5 MME: đo cái gì và kết quả",
              "MME chấm tri giác bằng câu hỏi Yes/No, mỗi ảnh có hai câu gần giống nhau với đáp án khác nhau. Accuracy đúng từng câu, Accuracy+ đòi hỏi đúng cả hai, điểm MME là tổng hai số. Fox tăng tổng điểm, nổi bật ở Position và Color. MME không dùng GPT-4V.")
add_pic(s, figpath(5), 0.89, 1.85, 6.6, 4.4, "Điểm MME theo tập con trên LLaVA-1.5 và InstructBLIP")
caption(s, 0.89, 6.3, 6.6, "Nguồn: paper, Figure 5 (Sampling, VCD, ICD, SID, Ours)", size=15)
text_card(s, 7.75, 1.85, 4.7, 5.0, [
    "Mỗi ảnh có hai câu hỏi Yes/No gần giống nhau, đáp án một Yes một No",
    "Accuracy: đúng từng câu; Accuracy+: đúng cả hai câu của ảnh; điểm MME = hai số cộng lại",
    "Fox nâng LLaVA-1.5 lên 613,33 (SID 600,00); Position 93,33 → 131,37, Color 150 → 165: các chiều phụ thuộc bằng chứng thị giác",
    "Shikra: 430,00 → 446,63 (phụ lục của paper)"], size=15)

s = new_slide(EB6, "6.6 MME: số liệu so với paper",
              "Bảng MME trên LLaVA-1.5. Paper chỉ nêu bằng chữ Position (baseline 93,33 lên 131,37), Color (150,00 lên 165,00), tổng của Fox 613,33 và của SID 600,00; các số còn lại nằm trong hình radar không đọc được nên để dấu gạch. Ours: tổng bốn tập con Existence, Count, Position, Color, trung bình ± độ lệch chuẩn qua 10 seed. Fox đạt 610,17 ± 12,28, sát 613,33 của paper.")
sm, fx, off = (P.mme_four("sampling", "sampling"), P.mme_four("fox", "fox"), P.mme_four("fox", "fox off"))
keys = ("existence", "count", "position", "color", "total")
def mrow(label, d, paper):
    return (label, [(paper.get(k), d[k] if d else None) for k in keys])
rows = [mrow("Sampling", sm, {}),
        ("Baseline trong paper", [(None, None), (None, None), (93.33, None), (150.00, None), (None, None)]),
        ("SID (paper)", [(None, None), (None, None), (None, None), (None, None), (600.00, None)]),
        mrow("Fox", fx, {"position": 131.37, "color": 165.00, "total": 613.33}),
        mrow("Fox tắt can thiệp", off, {})]
pe_table(s, ["Existence", "Count", "Position", "Color", "Total"], rows, 1.0, first_w=1.75, size=10, row_h=0.45, y=1.85, name="MME", show_n=False, ours_share=0.66)
text_card(s, 0.89, 5.2, 11.56, 1.75, [
    "Fox nâng tổng điểm so với Sampling: 557,83 lên 610,17 (10 seed), tăng nhiều nhất ở Count và Position; paper cũng nêu Position và Color tăng",
    "Ours: tắt phần can thiệp (fox off) cho 622,83 ± 12,40, nên phần tăng của Fox so với Sampling ở MME đến từ lượt chạy kép chứ không riêng từ can thiệp",
    "“–”: paper không nêu bằng chữ (số nằm trong hình radar)"], size=14)

s = new_slide(EB6, "6.7 Đánh giá mô tả ảnh bằng GPT-4V",
              "Đây là đánh giá riêng, bổ sung cho POPE và CHAIR, không phải MME. 50 ảnh COCO val2014, mô hình sinh mô tả, GPT-4V đóng vai giám khảo chấm Accuracy (đúng sự thật) và Detailedness (độ chi tiết). Cả hai đều tăng nên Fox không đạt kết quả bằng cách mô tả né tránh.")
add_pic(s, figpath(6), 0.89, 1.85, 6.6, 4.4, "GPT-4V chấm Accuracy và Detailedness trên ba backbone")
caption(s, 0.89, 6.3, 6.6, "Nguồn: paper, Figure 6", size=15)
text_card(s, 7.75, 1.85, 4.7, 5.0, [
    "Đánh giá riêng, bổ sung cho POPE và CHAIR; không phải MME",
    "50 ảnh COCO val2014: mô hình viết mô tả, GPT-4V chấm Accuracy (đúng sự thật) và Detailedness (độ chi tiết)",
    "LLaVA-1.5: Accuracy 5,89 → 7,04, Detailedness 5,82 → 6,19",
    "Cả hai cùng tăng: không phải mô tả né tránh"], size=15)

s = new_slide(EB6, "6.8 Ablation: head và cổng hợp nhất",
              "Trái: cùng ngân sách K head, chọn head theo chẩn đoán hơn chọn ngẫu nhiên. Phải: hợp nhất kiểu hybrid (Eq. 7) tốt hơn luôn cố định hoặc luôn động.")
add_pic(s, figpath(8), 0.89, 1.85, 5.6, 3.1, "Hiệu của head chẩn đoán trừ head ngẫu nhiên theo K")
caption(s, 0.89, 4.95, 5.6, "Chọn theo chẩn đoán hơn chọn ngẫu nhiên ở mọi K", size=15)
nm = {"fixed": "Luôn cố định (λ = α)", "dynamic": "Luôn động (λ = d_t)", "hybrid": "Hybrid (Eq. 7)"}
rows = [(nm[f], [(P.T14[f][i], D2["table14"][f][i]) for i in range(3)]) for f in P.T14]
pe_table(s, ["CHAIR_S", "CHAIR_I", "F1"], rows, 1.5, y=1.95, first_w=1.7, size=11, row_h=0.5, name="Chiến lược hợp nhất", x=6.7, w=5.75)
text_card(s, 0.89, 5.4, 11.56, 1.5, [
    "Chọn head theo chẩn đoán hơn chọn ngẫu nhiên: Mean Acc +0,36 đến +1,16 tuỳ K (paper). Ours: head ngẫu nhiên +4,54 so với +5,03 của Fox",
    "Hybrid cho CHAIR và F1 tốt nhất so với luôn cố định hoặc luôn động"], size=16)

# =========================== 7. KẾT LUẬN =================================================================
s = new_slide(EB7, "7 Kết luận và giới hạn",
              "Ba thành phần của Fox và kết quả; giới hạn do chính paper nêu.")
items = (("Chẩn đoán", "Tìm head rủi ro bằng chú ý vào system prompt và độ bất định thị giác: S = m_sys · H_vis"),
         ("Can thiệp", "Bão hoà logit attention của head rủi ro để cắt đường tắt, không huấn luyện lại"),
         ("Hợp nhất", "Cổng JSD hoà giải nhánh quan sát và nhánh can thiệp"),
         ("Kết quả", "Giảm ảo giác trên POPE, CHAIR, MME với độ trễ cùng cỡ contrastive decoding"))
for k, (head, body) in enumerate(items):
    text_card(s, 0.89, 1.9 + k * 1.2, 7.5, 1.1, [f"{k + 1}. {head}: {body}"], size=16)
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
k = [0]


def apx_fig(title, img, descr, cap, bullets, notes, fw=7.0, ours=None):
    k[0] += 1
    fig_slide(APPX_EB, f"A.{k[0]}  {title}", img, descr, cap, bullets, notes, ours=ours, fw=fw)


k[0] += 1
s = new_slide(APPX_EB, f"A.{k[0]}  Số học hữu hạn và bão hoà logit",
              "Máy tính lưu số với độ chính xác hữu hạn. Toán học: softmax không đổi khi trừ cùng một hằng số. Số học hữu hạn thì khác: Fox dựa vào đó để bão hoà logit (theo paper).")
add_pic(s, panel("theory_fp16"), 0.89, 1.8, 7.5, 3.5, "Khoảng cách giữa hai số fp16 liền kề theo độ lớn")
formula_stack(s, [("f_shift", "Toán học (số chính xác)", 1.0), ("f_cast", "Số học hữu hạn (fp16)", 1.0)], w=7.5, y=5.35, gap=0.05)
text_card(s, 8.65, 1.85, 3.8, 5.0, [
    "Máy tính lưu số thực với độ chính xác hữu hạn (fp16: khoảng ba chữ số có nghĩa)",
    "Số càng lớn thì hai số biểu diễn được liền kề càng cách xa (ở mức 10⁴ là 8)",
    "Về toán, trừ cùng một hằng số γ khỏi mọi logit không đổi softmax",
    "Trong số học hữu hạn thì khác; paper dựa vào đó để bão hoà logit"], size=16)


k[0] += 1
s = new_slide(APPX_EB, f"A.{k[0]}  Backbone mới và chi phí",
              "Qwen3-VL-8B và InternVL3-8B với siêu tham số mặc định: Fox vẫn cải thiện POPE-Adversarial và giảm CHAIR (theo paper). Fox cần hai lượt suy luận, độ trễ cùng cỡ VCD và SID.")
rows = []
for bb in ("Qwen3-VL-8B", "InternVL3-8B"):
    for m in ("sampling", "fox"):
        rows.append((f"{bb} · {'Sampling' if m == 'sampling' else 'Fox'}", [(P.T10[bb][m][i], D2["table10"][bb][m][i]) for i in range(4)]))
pe_table(s, ["POPE Acc", "POPE F1", "CHAIR_S", "CHAIR_I"], rows, 1.5, y=1.85, first_w=3.0, size=11, row_h=0.34, name="Backbone mới")
rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T6[m][0], D2["table6"][m][0]), (P.T6[m][1], D2["table6"][m][1]), (P.T6[m][2], D2["table6"][m][2])]) for m in P.T6]
pe_table(s, ["1/token (ms)", "10/token (ms)", "ACC (%)"], rows, 20.0, y=4.1, first_w=3.0, size=11, row_h=0.34, name="Độ trễ")
add_text(s, 0.89, 6.5, 11.56, 0.4, ["Trên: backbone mới. Dưới: độ trễ (paper A100, Ours 2×T4, chỉ so được tỉ lệ)."], size=14, color=GREY, after=0)


apx_fig("Hai cửa sổ tính m_V,tail", figpath(12), "Phân bố m_V,tail với tail=32 và tail=1", "Nguồn: paper, Figure 12 (Appendix A.1)",
        ["(a) cửa sổ làm mượt, tail = 32: hiệu hallucination − normal = +0,0013", "(b) cửa sổ tức thời, tail = 1: hiệu = +0,0018", "Cả hai cửa sổ đều chồng lên nhau"], "Fig 12", fw=7.9)
apx_fig("Độ tin cậy vào system prompt", figpath(13), "ROC của độ tin cậy vào system prompt, tail=32 và tail=1", "Nguồn: paper, Figure 13 (Appendix A.3)",
        ["Độ tin cậy vào system prompt (gộp mọi head) tách mẫu ảo giác khỏi mẫu đúng", "AUC 0,7626 (tail = 32) và 0,8226 (tail = 1)"], "Fig 13", fw=7.2)
apx_fig("Vùng layer can thiệp", figpath(7), "Độ mạnh chẩn đoán của H_vis theo layer", "Nguồn: paper, Figure 7",
        ["|AUC − 0,5| của H_vis theo layer (max và mean)", "Khung đỏ: vùng can thiệp mặc định, layer sớm đến giữa (2–13)"], "Fig 7", fw=7.2)
apx_fig("Vai trò của cổng JSD", figpath(19), "Giải mã không có cổng JSD mất thông tin ngữ cảnh", "Nguồn: paper, Figure 19",
        ["Không có cổng JSD: caption mất thông tin ngữ cảnh", "Có cổng (Fox): caption đúng"], "Fig 19", fw=7.0)
apx_fig("Độ nhạy siêu tham số", figpath(9), "CHAIR_S, CHAIR_I và F1 theo k, τ_JS và β trên LLaVA-1.5", "Nguồn: paper, Figure 9 (đường nét đứt: Sampling)",
        ["τ_JS chi phối mạnh nhất sự đánh đổi trung thực và thông tin", "k cho hiệu ứng nhẹ hơn; β vừa phải cho hiệu năng bền vững"], "Fig 9", fw=7.9)
apx_fig("Ví dụ định tính: mô tả ảnh", figpath(10), "Caption của LLaVA, VCD và Fox cho cùng một ảnh", "Nguồn: paper, Figure 10 (chữ đỏ: ảo giác)",
        ["Fox triệt các thực thể không có căn cứ nhưng giữ độ phong phú mô tả"], "Fig 10", fw=8.2)
k[0] += 1
s = new_slide(APPX_EB, f"A.{k[0]}  Vị trí truy vấn", "• Table 12 (cùng số liệu với Table 4): vị trí truy vấn Q")
names = {"random": "Random token", "mean_all": "Mean-pool (all tokens)", "x_last": "x_last only", "y_prev": "y_(t−1) only", "both": "x_last + y_(t−1) (Fox)"}
rows = [(names[a_], [(P.T12[a_][i], D2["table12"][a_][i]) for i in range(4)]) for a_ in P.T12]
pe_table(s, ["Acc", "F1", "CHAIR_S", "CHAIR_I"], rows, 1.5, first_w=3.0, name="Table 12")
add_text(s, 0.89, 5.6, 11.56, 0.7, [LEG], size=15, color=GREY, after=0)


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
    add_text(s, 0.89, 6.1, 11.56, 0.6, [LEG], size=15, color=GREY, after=0)


def appx_chair(bb, label):
    k[0] += 1
    s = new_slide(APPX_EB, f"Phụ lục A.{k[0]}  Table 2: CHAIR trên {label}", f"• Table 2, phần {label}: CHAIR_S và CHAIR_I")
    rows = [(P.LABEL[m] if m != "fox" else "Fox", [(P.T2[bb][m][i], D1["table2"][bb][m][i]) for i in range(2)]) for m in P.METHODS]
    pe_table(s, ["CHAIR_S", "CHAIR_I"], rows, 2.0, first_w=2.4, name=f"Table 2 {label}")
    add_text(s, 0.89, 6.1, 11.56, 0.6, [LEG], size=15, color=GREY, after=0)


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
add_text(s, 0.89, 5.6, 11.56, 0.7, [LEG], size=15, color=GREY, after=0)

k[0] += 1
s = new_slide(APPX_EB, f"Phụ lục A.{k[0]}  Table 7: độ nhạy của α", "• Table 7: Mean Acc và Mean F1 theo α")
rows = [(f"α = {a}", [(P.T7[a][i], D2["table7"][a][i]) for i in range(2)]) for a in P.T7]
pe_table(s, ["Mean Acc", "Mean F1"], rows, 1.0, first_w=3.0, name="Table 7")
add_text(s, 0.89, 4.5, 11.56, 0.9, ["Paper: trung bình ba split. Ours: chỉ POPE-adversarial, giải mã tham lam, một seed. " + LEG], size=15, color=GREY, after=0)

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
add_text(s, 0.89, 5.6, 11.56, 0.7, [LEG], size=15, color=GREY, after=0)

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
for col, secs in ((0.45, ["1", "2", "3"]), (4.7, ["4"]), (8.95, ["5", "6", "7", "ref"])):
    y = 1.85
    for k in secs:
        head = SECTION_NAMES.get(k, "Tài liệu tham khảo")
        subs = groups.get(k, [])
        add_text(toc, col, y, 3.7, 0.4, [head], size=19, bold=True, after=0)
        if not subs:
            pg_txt = str(ref_page) if k == "ref" else pages(k)
            add_text(toc, col + 3.55, y, 0.6, 0.4, [pg_txt], size=15, color=INK, align=PP_ALIGN.RIGHT, after=0)
        y += 0.4
        for sub, pg in subs:
            add_text(toc, col + 0.2, y, 3.55, 0.3, [sub], size=13, color=INK, after=0)
            add_text(toc, col + 3.55, y, 0.6, 0.3, [str(pg)], size=13, color=INK, align=PP_ALIGN.RIGHT, after=0)
            y += 0.292
        y += 0.1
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
SERIF = "Times New Roman"      # same family as the LaTeX formulas and the paper


def _serif_runs(shapes):
    for shp in shapes:
        if shp.shape_type == 6:                       # group
            _serif_runs(shp.shapes)
        if getattr(shp, "has_text_frame", False) and shp.has_text_frame:
            for para in shp.text_frame.paragraphs:
                for run in para.runs:
                    run.font.name = SERIF
        if getattr(shp, "has_table", False) and shp.has_table:
            for row in shp.table.rows:
                for cell in row.cells:
                    for para in cell.text_frame.paragraphs:
                        for run in para.runs:
                            run.font.name = SERIF


for sl in prs.slides:
    _serif_runs(sl.shapes)
for holder in list(prs.slide_layouts) + [prs.slide_master]:
    _serif_runs(holder.shapes)

out = os.path.join(REPO, "papers", "CS2229_figures_raw.pptx")
prs.save(out)
print("saved", out, "slides:", len(prs.slides))
