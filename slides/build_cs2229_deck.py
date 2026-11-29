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
FOOT = "CS2229 · Tái lập và kiểm toán Fox"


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
    m = re.match(r"(\d(?:\.\d)?)\s", title)
    key = m.group(1) if m else ("ref" if title.startswith("Tài liệu") else ("A" if title.startswith("Phụ lục") else None))
    if key:
        PAGES.setdefault(key, []).append(page_no[0])
    return s


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
D1 = P.build()
SECTIONS = [
    ("1  Bối cảnh và mục tiêu", [("1.1  Phát biểu bài toán", "1.1"), ("1.2  Fox: ý tưởng của paper", "1.2"),
                                 ("1.3  Mục tiêu của đồ án", "1.3")]),
    ("2  Phương pháp của paper", [("2.1  Chẩn đoán head rủi ro", "2.1"), ("2.2  Tổng quan Fox", "2.2"),
                                  ("2.3  Can thiệp và hợp nhất hai nhánh", "2.3")]),
    ("3  Thiết lập tái lập", [("3.1  Benchmark và độ đo", "3.1"), ("3.2  Thiết lập và quy trình kiểm chứng", "3.2")]),
    ("4  Kết quả tái lập", [("4.1  POPE và CHAIR trên LLaVA-1.5", "4.1"), ("4.2  Các backbone khác", "4.2"),
                            ("4.3  MME, MMBench, MathVista", "4.3")]),
    ("5  Kiểm toán cơ chế", [("5.1  Phần can thiệp ≈ cast logit fp16", "5.1"), ("5.2  Head, layer, cổng JSD", "5.2")]),
    ("6  Hạn chế và bất khả thi", [("", "6")]),
    ("7  Kết luận", [("", "7")]),
    ("Tài liệu tham khảo", [("", "ref")]),
    ("Phụ lục: hình trong paper", [("", "A")]),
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
        shp.text_frame.paragraphs[0].runs[0].text = "TÁI LẬP VÀ KIỂM TOÁN FOX (ICML 2026)"
        shp.text_frame.paragraphs[1].runs[0].text = "GIẢM ẢO GIÁC CHO MÔ HÌNH THỊ GIÁC – NGÔN NGỮ"
    elif shp.name == "Team":
        ps = shp.text_frame.paragraphs
        ps[0].runs[1].text = "[Giảng viên hướng dẫn]"
        ps[1].runs[1].text = "Nguyễn Tuấn Kiệt  ·  MSHV 26848106"
        ps[2].runs[0].text = "\t\t\t[Thành viên 2]  ·  MSHV [..........]"
cov.notes_slide.notes_text_frame.text = (
    "Em xin chào thầy cô và các bạn. Hôm nay nhóm em trình bày đồ án CS2229: tái lập và kiểm toán một paper "
    "ICML 2026 tên là Fox, đề xuất cách giảm ảo giác cho mô hình thị giác–ngôn ngữ. Nhóm em làm hai việc: kiểm "
    "tra các con số của paper có tái lập được không, và kiểm tra lời giải thích cơ chế của paper có đứng vững không.")

# --------------------------------------------------------------------------- #
# 1.1  problem formulation
# --------------------------------------------------------------------------- #
s = new_slide("1 · BỐI CẢNH VÀ MỤC TIÊU", "1.1 Phát biểu bài toán",
              "Đây là phần Problem Formulation của paper, viết lại thành đầu vào và đầu ra. Đầu vào là một đầu vào đa phương thức X chia thành ba phần: ảnh X_vis, "
              "chỉ dẫn hệ thống X_sys, và lịch sử văn bản X_txt. Đầu ra là chuỗi token Y sinh tự hồi quy, mỗi token có xác suất bằng softmax của mô hình. Ảo giác đối tượng là khi Y nêu một vật thể "
              "mà ảnh không có. Hình bên phải là ví dụ POPE của paper: LLaVA, InstructBLIP và Shikra trả lời có cho vật thể không tồn tại, còn Fox trả lời không.")
rows = (("Đầu vào", "ảnh · chỉ dẫn hệ thống (system prompt) · lịch sử văn bản", "f_input"),
        ("Đầu ra", "chuỗi token, sinh tự hồi quy", "f_output"),
        ("Mô hình", "xác suất token kế tiếp", "f_decode"),
        ("Ảo giác", "vật thể được nêu nhưng ảnh không có", "f_hallu"))
y = 1.95
for label, note, name in rows:
    add_text(s, 0.89, y, 1.6, 0.4, [label], size=18, bold=True, color=BLUE, after=0)
    add_text(s, 2.55, y + 0.02, 5.4, 0.4, [note], size=14, color=GREY, after=0)
    h = formula(s, name, 0.89, y + 0.42, 7.1, scale=1.25)
    y += 0.42 + h + 0.22
fig(s, 11, 8.3, 1.95, 4.15, 4.4, "ví dụ POPE: LLaVA, InstructBLIP, Shikra trả lời có cho vật thể không tồn tại, Fox trả lời không")
caption(s, 8.3, 6.4, 4.15, "Hình 11 của paper: ví dụ POPE (chữ đỏ: ảo giác)")

# --------------------------------------------------------------------------- #
# 1.2  Fox idea
# --------------------------------------------------------------------------- #
s = new_slide("1 · BỐI CẢNH VÀ MỤC TIÊU", "1.2 Fox: ý tưởng của paper",
              "Hình bên trái là Figure 1 của paper. Phần a là bằng chứng ngược với giả định rằng ảo giác do chú ý ảnh quá ít. Phần b chẩn đoán đường tắt bệnh lý: đỉnh chú ý nằm ở system prompt. "
              "Phần c so sánh với cách tăng chú ý thô: Fox can thiệp có chọn lọc vào các nút rủi ro. Hình bên phải là Figure 2, mô hình nhân quả: đường tắt từ chỉ dẫn hệ thống qua head rủi ro H_R đến đầu ra, "
              "và Fox cắt đường đó bằng toán tử do. Công thức bên dưới viết hai đường: đường tắt và đường trung thực qua ảnh.")
fig(s, 1, 0.89, 1.95, 4.5, 4.4, "bằng chứng ngược với giả định cường độ chú ý, đường tắt bệnh lý ở system prompt, và can thiệp có chọn lọc")
caption(s, 0.89, 6.4, 4.5, "Hình 1 của paper")
fig(s, 2, 5.7, 1.95, 6.75, 2.5, "mô hình nhân quả: quan sát (đường tắt từ X_sys qua H_R) và can thiệp do(H_R)")
caption(s, 5.7, 4.45, 6.75, "Hình 2 của paper: mô hình nhân quả, quan sát và can thiệp")
formula(s, "f_shortcut", 5.7, 5.0, 6.75, scale=1.05, align="center")
add_text(s, 5.7, 6.1, 6.75, 0.6, ["Fox cắt đường tắt bằng toán tử do(H_R), không huấn luyện lại mô hình"], size=16, color=INK, after=0)

# --------------------------------------------------------------------------- #
# 1.3  objectives
# --------------------------------------------------------------------------- #
s = new_slide("1 · BỐI CẢNH VÀ MỤC TIÊU", "1.3 Mục tiêu của đồ án",
              "Mục tiêu có ba phần. Một, tái lập: số trong các bảng của paper có ra giống không khi chạy trên phần cứng của nhóm. Hai, kiểm toán: "
              "nếu hiệu ứng có thật, thì cơ chế paper mô tả có phải là thứ tạo ra nó không. Ba, phân loại mọi chỗ lệch: do code của nhóm, hay do paper "
              "hoặc bản phát hành không cung cấp đủ thông tin. Quy tắc nhóm đặt ra: lệch do code của mình thì viết thêm và chạy; lệch do thiếu thông tin thì giải thích rồi bỏ, ghi là bất khả thi. "
              "Phạm vi là năm backbone, năm benchmark, trên hai GPU T4 của Kaggle, fp16, không lượng tử hóa vì lượng tử hóa sẽ phá đúng đại lượng đang đo.")
add_text(s, 0.89, 2.0, 11.56, 0.5, ["Tái lập các bảng của paper và kiểm tra lời giải thích của nó."], size=20, color=INK, after=0)
cards = (("1", "Tái lập", ["Số trong Table 1 đến 15", "có ra giống không?"]),
         ("2", "Kiểm toán", ["Cơ chế paper mô tả có phải", "là thứ tạo ra hiệu ứng?"]),
         ("3", "Phân loại chỗ lệch", ["Do code của nhóm,", "hay do paper thiếu thông tin?"]))
for k, (n, head, body) in enumerate(cards):
    x = 0.89 + k * 3.92
    add_card(s, x, 2.8, 3.72, 2.9)
    add_badge(s, x + 0.22, 3.02, n)
    add_text(s, x + 0.85, 3.05, 2.8, 0.5, [head], size=21, bold=True, after=0)
    add_text(s, x + 0.25, 3.85, 3.3, 1.6, [[(t, {"bold": False})] for t in body], size=18, color=BLUE, after=4)
add_card(s, 0.89, 5.95, 11.56, 0.85, STRIP)
add_text(s, 1.14, 6.02, 11.1, 0.75,
         [[("Phạm vi: ", {"bold": True}), ("5 backbone · POPE, CHAIR, MME, MMBench, MathVista · 2×T4 trên Kaggle, fp16, không lượng tử hóa", {})]],
         size=18, anchor=MSO_ANCHOR.MIDDLE, after=0)

# --------------------------------------------------------------------------- #
# 2.1  diagnose
# --------------------------------------------------------------------------- #
s = new_slide("2 · PHƯƠNG PHÁP CỦA PAPER", "2.1 Chẩn đoán head rủi ro",
              "Bước một của Fox là chọn head nào cần can thiệp, bằng bốn công thức. Phương trình hai đo m_sys: khối lượng chú ý của head lên các token của system prompt, trung bình trên tập truy vấn quan trọng Q. "
              "Phương trình ba chuẩn hóa chú ý riêng trên các token ảnh rồi lấy entropy, gọi là H_vis: càng cao thì head càng phân tán, không bám được bằng chứng thị giác. "
              "Phương trình bốn nhân hai đại lượng thành điểm rủi ro S. Fox giữ top-k head theo S, với k bằng 0,45 ở LLaVA-1.5, chỉ ở các layer sớm đến giữa, và chỉ tại các bước giải mã quan trọng: token cuối của tiền tố và token vừa sinh.")
y = 1.95
for name, note in (("f_msys", "khối lượng chú ý lên system prompt"), ("f_ahat", "chú ý chuẩn hóa riêng trên token ảnh"),
                   ("f_hvis", "entropy: head càng phân tán thì H_vis càng cao"), ("f_S", "điểm rủi ro: tích của hai đại lượng")):
    add_text(s, 0.89, y, 7.2, 0.3, [note], size=14, color=GREY, after=0)
    h = formula(s, name, 0.89, y + 0.3, 7.4, scale=0.95)
    y += 0.3 + h + 0.12
add_card(s, 8.6, 1.95, 3.85, 4.65, STRIP)
add_text(s, 8.85, 2.1, 3.4, 4.4,
         [[("Chọn head", {"bold": True, "size": 20})],
          "Giữ top-k head theo S (k = 0,45 với LLaVA-1.5)",
          "Chỉ layer sớm đến giữa: paper nêu 2–13, code phát hành dùng 2–15",
          "Chỉ tại các bước quan trọng: token cuối của tiền tố và token vừa sinh"],
         size=16, bullet=False, after=10)

# --------------------------------------------------------------------------- #
# 2.1b  evidence figures
# --------------------------------------------------------------------------- #
s = new_slide("2 · PHƯƠNG PHÁP CỦA PAPER", "2.1 Bằng chứng của paper cho chẩn đoán",
              "Hai hình của paper ủng hộ bước chẩn đoán. Figure 3 cho thấy điểm rủi ro chung S phân biệt quỹ đạo ảo giác với quỹ đạo đúng: đường ROC có AUC khoảng 0,818. "
              "Figure 7 cho độ mạnh chẩn đoán của H_vis theo từng layer, khung đỏ là vùng can thiệp mặc định. Đây là các tuyên bố của paper; phần kiểm toán của nhóm kiểm tra liệu chúng có giải thích được hiệu ứng không.")
fig(s, 3, 0.89, 1.95, 6.0, 3.6, "đường ROC và phân bố điểm rủi ro chung S của mẫu đúng và mẫu ảo giác")
caption(s, 0.89, 5.6, 6.0, "Hình 3 của paper: S tách mẫu ảo giác khỏi mẫu đúng")
fig(s, 7, 7.15, 1.95, 5.3, 3.6, "độ mạnh chẩn đoán của H_vis theo từng layer, khung đỏ là vùng can thiệp")
caption(s, 7.15, 5.6, 5.3, "Hình 7 của paper: độ mạnh chẩn đoán theo layer")
add_text(s, 0.89, 6.1, 11.56, 0.7, ["Hai hình là tuyên bố của paper. Kiểm toán của nhóm ở Phần 5 kiểm tra xem chúng có giải thích được hiệu ứng hay không."],
         size=16, color=INK, after=0)

# --------------------------------------------------------------------------- #
# 2.2  Fox overview
# --------------------------------------------------------------------------- #
s = new_slide("2 · PHƯƠNG PHÁP CỦA PAPER", "2.2 Tổng quan Fox",
              "Đây là Figure 4 của paper: toàn bộ khung Fox. Từ trái sang phải: LVLM xử lý ảnh, chỉ dẫn hệ thống và câu hỏi. Bước một chẩn đoán các nút rủi ro bằng điểm kết hợp m_sys và H_vis. "
              "Bước hai là can thiệp logit bằng bão hòa số học, trừ một hằng số lớn vào attention logit của các head rủi ro. Bước ba là hợp nhất thích nghi: hai phân bố, quan sát và can thiệp, được hòa giải bằng cổng dựa trên độ phân kỳ Jensen-Shannon. "
              "Hình này là mô tả của paper về cách Fox hoạt động; phần kiểm toán sẽ kiểm tra bước hai.")
fig(s, 4, 0.89, 1.95, 11.56, 4.2, "khung tổng quan của Fox: chẩn đoán nút rủi ro, can thiệp logit, hợp nhất bằng cổng JSD")
caption(s, 0.89, 6.25, 11.56, "Hình 4 của paper: (1) chẩn đoán nhân quả · (2) can thiệp bằng bão hòa số học · (3) giải mã thích nghi", size=14)

# --------------------------------------------------------------------------- #
# 2.3  equations 5 to 7
# --------------------------------------------------------------------------- #
s = new_slide("2 · PHƯƠNG PHÁP CỦA PAPER", "2.3 Can thiệp và hợp nhất hai nhánh",
              "Bước hai và ba bằng công thức. Phương trình năm: với các head rủi ro, trừ hằng số gamma khỏi attention logit rồi chiếu về độ chính xác số của mô hình; các head khác giữ nguyên. Softmax của logit đã sửa cho phân bố chú ý sau can thiệp. "
              "Phương trình sáu: hai nhánh, quan sát và can thiệp, được so sánh bằng độ phân kỳ Jensen-Shannon trên tập ứng viên đã cắt đuôi theo ngưỡng beta. Phương trình bảy: nếu hai nhánh đồng thuận, d_t nhỏ hơn tau, dùng hệ số cố định alpha; nếu bất đồng thì dùng chính d_t. "
              "Logit cuối là tổng của logit quan sát và logit can thiệp nhân với lambda. Mặc định alpha 2, beta 0,1, tau 0,2, gamma khoảng mười nghìn.")
add_text(s, 0.89, 1.95, 5.7, 0.4, ["Can thiệp (nhánh P_do)"], size=20, bold=True, color=BLUE, after=0)
y = 2.45
for name in ("f_inter", "f_Atilde"):
    y += formula(s, name, 0.89, y, 5.7, scale=1.2) + 0.4
add_text(s, 6.95, 1.95, 5.5, 0.4, ["Hợp nhất hai nhánh"], size=20, bold=True, color=BLUE, after=0)
y = 2.45
for name in ("f_Vt", "f_dt", "f_lambda", "f_zfinal"):
    y += formula(s, name, 6.95, y, 5.5, scale=1.05) + 0.3
add_card(s, 0.89, 6.1, 11.56, 0.7, STRIP)
add_text(s, 1.14, 6.14, 11.1, 0.62,
         [[("Mặc định: ", {"bold": True}), ("α = 2 · β = 0,1 · τ_JS = 0,2 · γ ≈ 10⁴ · k = 0,45 (LLaVA-1.5) · không huấn luyện lại, chậm hơn ~2 lần (paper 1,87×, nhóm đo 2,03×)", {})]],
         size=15, anchor=MSO_ANCHOR.MIDDLE, after=0)

# --------------------------------------------------------------------------- #
# 3.1  benchmarks
# --------------------------------------------------------------------------- #
s = new_slide("3 · THIẾT LẬP TÁI LẬP", "3.1 Benchmark và độ đo",
              "Nhóm dùng năm benchmark. POPE và CHAIR là hai benchmark chính của paper, ở Table 1, 2, 8 và 9. MME, MMBench và MathVista xuất hiện ở các hình và Table 11. "
              "Với MMBench nhóm báo cả CircularEval, trong đó mỗi câu được hỏi một lần cho mỗi phép xoay thứ tự đáp án và chỉ tính đúng khi đúng cả các lần. Với MathVista nhóm chỉ dùng tập trắc nghiệm 500 câu, "
              "vì bộ chấm chính thức cần một mô hình ngôn ngữ để trích đáp án; đây là một deviation đã khai.")
rows = [["Benchmark", "Nhiệm vụ", "Độ đo", "Quy mô"],
        ["POPE", "Hỏi có/không về từng vật thể", "Accuracy, F1 (cao hơn tốt hơn)", "3 split × 3000 câu"],
        ["CHAIR", "Mô tả ảnh, đếm vật thể bịa", "CHAIR_S, CHAIR_I (thấp hơn tốt hơn)", "500 ảnh COCO val2014"],
        ["MME", "Câu hỏi có/không, 14 nhiệm vụ", "Điểm Perception, Cognition", "10 seed"],
        ["MMBench", "Trắc nghiệm nhiều lĩnh vực", "Accuracy; CircularEval", "dev: 4377 câu"],
        ["MathVista", "Trắc nghiệm toán và hình", "Accuracy", "500 câu trắc nghiệm"]]
add_table(s, 0.89, 2.05, 11.56, [1.6, 3.6, 3.6, 2.76], rows, size=16, row_h=0.62, name="Bảng benchmark")
add_text(s, 0.89, 6.05, 11.56, 0.7, ["Tập 500 ảnh CHAIR của paper không được nêu tên, nên CHAIR_S dịch tới 5,20 điểm giữa các lần rút ảnh khác nhau."],
         size=16, color=INK, after=0)

# --------------------------------------------------------------------------- #
# 3.1b  metrics as formulas
# --------------------------------------------------------------------------- #
s = new_slide("3 · THIẾT LẬP TÁI LẬP", "3.1 Độ đo dưới dạng công thức",
              "Hai benchmark chính viết lại thành đầu vào và đầu ra. POPE là bài toán có hoặc không: đầu vào là ảnh I và câu hỏi về một vật thể o, đầu ra là có hoặc không. Độ đo là accuracy và F1, cao hơn là tốt hơn. "
              "CHAIR là mô tả ảnh: đếm số caption có ít nhất một vật thể bịa, gọi là CHAIR_S, và tỉ lệ vật thể bịa trên tổng vật thể được nêu, gọi là CHAIR_I. Thấp hơn là tốt hơn. Cả hai tính trên số liệu của chính nhóm, không lấy từ paper.")
add_text(s, 0.89, 1.95, 5.6, 0.4, ["POPE: đầu vào, đầu ra"], size=20, bold=True, color=BLUE, after=0)
y = 2.5
for name in ("f_pope_io", "f_pope_q", "f_pope_acc"):
    y += formula(s, name, 0.89, y, 5.7, scale=1.2) + 0.4
add_text(s, 6.95, 1.95, 5.5, 0.4, ["CHAIR: caption → số vật thể bịa"], size=20, bold=True, color=BLUE, after=0)
y = 2.5
for name in ("f_chair_s", "f_chair_i"):
    y += formula(s, name, 6.95, y, 5.5, scale=1.0) + 0.5
add_text(s, 6.95, y + 0.1, 5.5, 1.2, ["Caption do mô hình sinh cho ảnh COCO; vật thể được so với nhãn của ảnh."], size=15, color=INK, after=0)

# --------------------------------------------------------------------------- #
# 3.2  setup
# --------------------------------------------------------------------------- #
s = new_slide("3 · THIẾT LẬP TÁI LẬP", "3.2 Thiết lập và quy trình kiểm chứng",
              "Về thiết lập: năm backbone gồm LLaVA-1.5, InstructBLIP, Shikra, Qwen3-VL-8B và InternVL3-8B; bảy phương pháp gồm Sampling, VCD, ICD, OPERA, CausalMM, SID và Fox. "
              "Baseline trên LLaVA-1.5 chạy mười seed. Phần cứng là hai GPU T4 16 GB trên Kaggle, mỗi session tối đa 12 giờ. Về quy trình: nhóm viết dự đoán trước khi chạy, ghi vào tài liệu, rồi mới chạy và chấm; "
              "mọi chỗ đổi so với kế hoạch được ghi vào một tệp deviation. Kernel của nhóm được kiểm trùng từng bit với code chép nguyên văn từ bản phát hành.")
stats = (("5", "backbone"), ("7", "phương pháp so sánh"), ("10", "seed cho baseline LLaVA-1.5"), ("2×T4", "fp16, không lượng tử hóa"))
for k, (num, cap) in enumerate(stats):
    x = 0.89 + k * 2.95
    add_card(s, x, 2.05, 2.75, 1.9)
    add_text(s, x + 0.1, 2.15, 2.55, 0.9, [num], size=44, bold=True, color=BLUE, align=PP_ALIGN.CENTER, after=0)
    add_text(s, x + 0.15, 3.1, 2.45, 0.8, [cap], size=16, color=INK, align=PP_ALIGN.CENTER, after=0)
steps = ["Viết dự đoán trước khi chạy", "Chạy trên Kaggle", "Chấm theo dự đoán", "Ghi mọi chỗ lệch vào deviation"]
for k, t in enumerate(steps):
    x = 0.89 + k * 3.0
    add_box(s, x, 4.3, 2.55, 0.95, [t], fill=STRIP, size=16)
    if k < 3:
        add_arrow(s, x + 2.6, 4.6, 0.32, 0.3)
add_text(s, 0.89, 5.55, 11.56, 1.3,
         ["Kernel của nhóm trùng từng bit với code chép nguyên văn từ bản phát hành (reference.py)",
          "Hơn 1100 test; mỗi lần phát hành một round đều qua cổng kiểm tra tự động"], size=17, color=NAVY, bullet=True, after=6)

# --------------------------------------------------------------------------- #
# 4.1  POPE
# --------------------------------------------------------------------------- #
s = new_slide("4 · KẾT QUẢ TÁI LẬP", "4.1 POPE trên LLaVA-1.5 (Table 1)",
              "Đây là Table 1 của paper, phần LLaVA-1.5, với cột ours là kết quả nhóm đo. Mỗi ô là trung bình qua các seed hiện có. Baseline Sampling khớp paper trong 0,05 điểm trên split adversarial: 76,72 so với 76,77. "
              "Fox khớp paper: 81,76 so với 81,93 trên adversarial, và lệch không quá 0,17 ở cả ba split. Hiệu ứng của Fox trên adversarial là cộng 5,03 điểm, khoảng tin cậy 90 phần trăm từ 4,68 đến 5,38 trên mười seed, so với 5,16 của paper. "
              "Hàng OPERA khớp vì dùng đúng giao thức mười token của chính OPERA. Các hàng VCD, ICD, CausalMM và SID lệch nhiều hơn vì nhóm tự cài hoặc chạy lại; riêng VCD và ICD trong paper dựa trên các cờ của bản phát hành vốn là code chết.")
hdr = [["Method", ("Random", {}), "", ("Popular", {}), "", ("Adversarial", {}), ""], ["", "Paper", "Ours", "Paper", "Ours", "Paper", "Ours"]]
rows = hdr[:]
for m in P.METHODS:
    row = [P.LABEL[m] if m != "fox" else "Fox"]
    for i in range(3):
        pv = P.T1[P.LLAVA][m][i]
        ov = D1["table1"][P.LLAVA][m][i]
        ov = ov[0] if ov else None
        row.append((fmt(pv), {"color": GREY, "bold": False}))
        row.append((fmt(ov), {"bold": True, "fill": tint(pv, ov, 1.0) or "FFFFFF"}))
    rows.append(row)
tbl = add_table(s, 0.89, 1.95, 11.56, [2.0, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], rows, header_rows=2, size=15, row_h=0.42, name="Table 1 LLaVA-1.5")
for a, b in ((1, 2), (3, 4), (5, 6)):
    tbl.cell(0, a).merge(tbl.cell(0, b))
add_text(s, 0.89, 6.1, 11.56, 0.8,
         [[("Fox − Sampling (Adversarial): ", {"bold": True}), ("paper +5,16 · ours +5,03 [+4,68; +5,38], 10 seed. ", {}),
           ("Nền xanh: lệch ≤ 1 điểm; vàng: ≤ 3; đỏ: hơn.", {"color": GREY, "size": 14})]], size=17, after=0)

# --------------------------------------------------------------------------- #
# 4.1b CHAIR
# --------------------------------------------------------------------------- #
s = new_slide("4 · KẾT QUẢ TÁI LẬP", "4.1 CHAIR trên LLaVA-1.5 (Table 2)",
              "Đây là Table 2, phần LLaVA-1.5. Với CHAIR kết luận yếu hơn POPE. Hàng Fox khớp: CHAIR_S 46,82 so với 46,40. Nhưng baseline Sampling của nhóm là 53,96 so với 57,60 của paper, nên hiệu ứng, tức hiệu Fox trừ Sampling, "
              "là trừ 6,98 điểm so với trừ 11,20 của paper, và không tái lập. Lý do đã đo được: tập 500 ảnh COCO của paper không được nêu tên, nhóm rút năm tập ảnh khác nhau và CHAIR_S dịch 5,20 điểm, "
              "lớn hơn phần lớn khoảng cách. Vì thế nhóm xem mức tuyệt đối của CHAIR là bất khả thi tái lập, và chỉ so hiệu ứng. Hàng OPERA nay đã đủ 500 ảnh: 51,20, khoảng tin cậy 95 phần trăm từ 46,8 đến 55,6, chứa 49,00 của paper.")
hdr = [["Method", "CHAIR_S", "", "CHAIR_I", ""], ["", "Paper", "Ours", "Paper", "Ours"]]
rows = hdr[:]
for m in P.METHODS:
    row = [P.LABEL[m] if m != "fox" else "Fox"]
    for i in range(2):
        pv = P.T2[P.LLAVA][m][i]
        ov = D1["table2"][P.LLAVA][m][i]
        ov = ov[0] if ov else None
        row.append((fmt(pv), {"color": GREY, "bold": False}))
        row.append((fmt(ov), {"bold": True, "fill": tint(pv, ov, 2.0 if i == 0 else 1.0) or "FFFFFF"}))
    rows.append(row)
tbl = add_table(s, 0.89, 1.95, 11.56, [2.4, 2.2, 2.2, 2.2, 2.2], rows, header_rows=2, size=15, row_h=0.42, name="Table 2 LLaVA-1.5")
tbl.cell(0, 1).merge(tbl.cell(0, 2))
tbl.cell(0, 3).merge(tbl.cell(0, 4))
add_text(s, 0.89, 6.1, 11.56, 0.8,
         [[("Fox − Sampling (CHAIR_S): ", {"bold": True}), ("paper −11,20 · ours −6,98 [−9,25; −4,71], không tái lập. ", {}),
           ("Tập ảnh của paper không phục hồi được (dịch 5,20 điểm).", {"color": GREY, "size": 14})]], size=17, after=0)

# --------------------------------------------------------------------------- #
# 4.2  other backbones
# --------------------------------------------------------------------------- #
s = new_slide("4 · KẾT QUẢ TÁI LẬP", "4.2 Các backbone khác (Table 1, 10)",
              "Bảng này gom hiệu ứng của Fox, tức Fox trừ Sampling trên POPE adversarial, ở năm backbone. LLaVA-1.5 và InstructBLIP cùng dấu và cùng cỡ với paper. Shikra thì không: mức tuyệt đối của Sampling thấp hơn paper khoảng năm điểm "
              "và Fox thấp hơn Sampling. Qwen3-VL cần giải thích kỹ: với câu hỏi trần, ba mươi phần trăm câu trả lời bắt đầu bằng từ Based, và vì harness chỉ sinh một token, bộ chấm coi nó là có; mức Sampling chỉ đạt 67,8. "
              "Thêm câu lệnh trả lời một từ thì mức về 87,32, sát paper 86,43, nhưng hiệu ứng của Fox là âm 0,43 ở cả ba seed. Lưu ý câu lệnh này được chọn sau khi thấy khoảng cách, nên nó xác nhận chẩn đoán chứ không xác nhận prompt của paper. "
              "InternVL3 dùng câu hỏi trần, đang chạy lại với câu lệnh một từ.")
iv = D1["table1"]
def gap(bb, fox, samp):
    return iv[bb][fox][2][0] - iv[bb][samp][2][0]
ib = gap(P.IBLIP, "fox", "sampling")
sk = gap(P.SHIKRA, "fox", "sampling")
rows = [["Backbone", "Paper", "Ours", ("Ghi chú", {"align": PP_ALIGN.LEFT})],
        ["LLaVA-1.5", "+5,16", f"+{gap(P.LLAVA, 'fox', 'sampling'):.2f}".replace(".", ","), ("10 seed; khớp", {"align": PP_ALIGN.LEFT})],
        ["InstructBLIP", "+3,27", f"+{ib:.2f}".replace(".", ","), ("τ_JS = 0,2; 3 seed; cùng dấu", {"align": PP_ALIGN.LEFT})],
        ["Shikra", "+3,20", f"{sk:.2f}".replace(".", ",").replace("-", "−"), ("giao thức 10 token; Sampling thấp hơn paper ~5 điểm", {"align": PP_ALIGN.LEFT})],
        ["Qwen3-VL-8B", "+0,60", ("−0,43", {"fill": AMBER}), ("câu lệnh một từ (câu hỏi trần: +2,05, 30% câu bị cắt ở “Based”)", {"align": PP_ALIGN.LEFT})],
        ["InternVL3-8B", "+0,74", ("+3,21", {"fill": AMBER}), ("câu hỏi trần; chạy lại với câu lệnh một từ đang diễn ra", {"align": PP_ALIGN.LEFT})]]
add_table(s, 0.89, 2.0, 11.56, [2.3, 1.3, 1.3, 6.66], rows, size=16, row_h=0.62, name="Hiệu ứng Fox theo backbone")
add_text(s, 0.89, 5.95, 11.56, 0.9,
         ["Hiệu ứng = Fox − Sampling trên POPE-Adversarial. Câu lệnh một từ được chọn sau khi thấy khoảng cách: nó xác nhận chẩn đoán, không xác nhận prompt của paper."],
         size=16, color=INK, after=0)

# --------------------------------------------------------------------------- #
# 4.3  MME / MMBench / MathVista
# --------------------------------------------------------------------------- #
s = new_slide("4 · KẾT QUẢ TÁI LẬP", "4.3 MME, MMBench và MathVista",
              "Ba benchmark ngoài POPE và CHAIR. MME, mười seed: tắt phần can thiệp thì điểm tăng 58,4, khoảng tin cậy 90 phần trăm từ cộng 44,9 đến cộng 71,9, nghĩa là phần can thiệp trừ điểm, và lợi ích còn lại của Fox đến từ lượt chạy kép. "
              "MMBench: hiệu ứng cùng dấu paper nhưng nhỏ hơn, cộng 0,36 so với cộng 0,7, trong khi mức tuyệt đối của nhóm cao hơn paper tới tám điểm; CircularEval kéo mức xuống nhưng quá tay. Một điểm cần nói thật: ở CircularEval, trên một seed, "
              "Fox hơn Sampling 3,29, ngoài khoảng dự đoán đã đăng ký trước, nên nhóm đang chạy thêm hai seed để biết đó là hiệu ứng hay nhiễu. MathVista, mười seed: Fox thấp hơn Sampling 0,94, ngược dấu paper.")
cards = (("MME · 10 seed", "+58,4", "điểm khi tắt can thiệp (fox off − Fox), khoảng 90%: +44,9 đến +71,9"),
         ("MMBench", "+0,36", "Fox − Sampling, 3 seed (paper +0,7); mức tuyệt đối 71,96 so với 63,1 của paper"),
         ("MathVista · 10 seed", "−0,94", "Fox − Sampling, khoảng 90%: −1,65 đến −0,23 (paper +0,63)"))
for k, (head, num, body) in enumerate(cards):
    x = 0.89 + k * 3.92
    add_card(s, x, 2.05, 3.72, 3.65)
    add_text(s, x + 0.25, 2.2, 3.3, 0.5, [head], size=20, bold=True, after=0)
    add_text(s, x + 0.25, 2.8, 3.3, 1.0, [num], size=44, bold=True, color=BLUE, after=0)
    add_text(s, x + 0.25, 3.95, 3.25, 1.7, [body], size=16, color=INK, after=0)
add_card(s, 0.89, 5.95, 11.56, 0.85, STRIP)
add_text(s, 1.14, 6.02, 11.1, 0.75,
         [[("CircularEval, 1 seed: ", {"bold": True}), ("Fox − Sampling = +3,29, ngoài khoảng dự đoán trước [−2,0; +2,5]; chạy thêm 2 seed để kiểm tra.", {})]],
         size=17, anchor=MSO_ANCHOR.MIDDLE, after=0)

# --------------------------------------------------------------------------- #
# 4.3b  MME figure
# --------------------------------------------------------------------------- #
s = new_slide("4 · KẾT QUẢ TÁI LẬP", "4.3 MME: hình của paper và số đo của nhóm",
              "Figure 5 của paper cho điểm MME theo từng tập con trên LLaVA-1.5 và InstructBLIP: Fox được báo là cải thiện tổng điểm trên mọi backbone. Nhóm đo MME bằng một bộ chấm tự viết vì bản phát hành không kèm script MME. "
              "Kết quả của nhóm có chiều khác: tắt phần can thiệp thì điểm tăng 58,4 trên mười seed, nên phần can thiệp trừ điểm, còn lợi ích của Fox so với baseline đến từ lượt chạy kép.")
fig(s, 5, 0.89, 1.95, 7.6, 4.3, "điểm MME theo tập con trên LLaVA-1.5 và InstructBLIP")
caption(s, 0.89, 6.3, 7.6, "Hình 5 của paper: MME trên LLaVA-1.5 và InstructBLIP (Sampling, VCD, ICD, SID, Fox)")
add_card(s, 8.8, 1.95, 3.65, 4.4)
add_text(s, 9.05, 2.1, 3.2, 0.4, ["Nhóm đo"], size=20, bold=True, color=BLUE, after=0)
add_text(s, 9.05, 2.7, 3.2, 1.0, ["+58,4"], size=44, bold=True, color=BLUE, after=0)
add_text(s, 9.05, 3.85, 3.2, 2.4, ["điểm khi tắt can thiệp (fox off − Fox), 10 seed; khoảng 90%: +44,9 đến +71,9. Phần can thiệp trừ điểm; Fox hơn baseline nhờ lượt chạy kép."], size=15, color=INK, after=0)

# --------------------------------------------------------------------------- #
# 5.1  mechanism: native chart
# --------------------------------------------------------------------------- #
s = new_slide("5 · KIỂM TOÁN CƠ CHẾ", "5.1 Phần can thiệp ≈ phép cast logit fp16",
              "Đây là phát hiện chính của nhóm. Biểu đồ cho mức tăng POPE adversarial dưới sampling. Fox đầy đủ cho cộng 5,03. Nếu chọn head ngẫu nhiên thay vì head được chẩn đoán, mức tăng chỉ kém 0,49. "
              "Nếu bỏ phần can thiệp và chỉ giữ hợp nhất hai nhánh, được cộng 2,21. Nếu giữ can thiệp nhưng tính logit ở fp32, được cộng 2,20, gần như bằng nhau. Lý do toán học: phép trừ gamma khỏi mọi key tại cùng một query bị softmax triệt tiêu vì softmax bất biến theo phép dịch; "
              "thứ còn sống sót là phép cast logit về fp16, với lưới làm tròn rộng 8. Một biến thể chỉ làm tròn, không trừ gamma, tương đương Fox theo kiểm định TOST. Phát biểu an toàn: hiệu ứng 5,03 xấp xỉ hợp nhất khoảng 2,2 cộng làm tròn khoảng 2,8. "
              "Nhóm không nói hiệu ứng chỉ là làm tròn, vì bỏ qua phần hợp nhất; và các kết luận này chỉ cho LLaVA-1.5.")
cd = CategoryChartData()
cd.categories = ["Fox đầy đủ", "Head ngẫu nhiên", "Chỉ hợp nhất (fox off)", "Logit fp32", "Đúng mô tả Phụ lục B"]
cd.add_series("Mức tăng POPE-Adv", (5.03, 4.54, 2.21, 2.20, 0.40))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.89), Inches(2.0), Inches(6.4), Inches(4.5), cd)
gf.name = "Mức tăng theo biến thể"
ch = gf.chart
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = "Mức tăng POPE-Adversarial so với Sampling (điểm)"
for r in ch.chart_title.text_frame.paragraphs[0].runs:
    set_run(r, 15, NAVY, True)
plot = ch.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = '+0.00'
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(14)
dl.font.name = "Arial"
dl.font.color.rgb = rgb(NAVY)
ser = plot.series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = rgb("9DB3DD")
pt0 = ser.points[0]
pt0.format.fill.solid()
pt0.format.fill.fore_color.rgb = rgb(BLUE)
ca, va = ch.category_axis, ch.value_axis
ca.reverse_order = True
ca.tick_labels.font.size = Pt(14)
ca.tick_labels.font.name = "Arial"
ca.tick_labels.font.color.rgb = rgb(NAVY)
ca.format.line.fill.background()
va.visible = False
va.has_major_gridlines = False
va.maximum_scale = 6.2
va.minimum_scale = 0
add_text(s, 7.55, 2.0, 4.9, 4.6,
         ["Trừ γ khỏi mọi key tại một query bị softmax triệt tiêu; cái sống sót là cast logit về fp16 (lưới ULP = 8,0 ở γ = 10⁴)",
          "Biến thể chỉ làm tròn, không trừ γ, tương đương Fox theo TOST (Δ = ±0,5)",
          "Head ngẫu nhiên chỉ kém 0,49 trên 5,03",
          [("Fox +5,03 ≈ hợp nhất ~2,2 + làm tròn ~2,8", {"bold": True, "color": BLUE})]],
         size=17, bullet=True, after=9)

# --------------------------------------------------------------------------- #
# 5.1b  why subtracting gamma does nothing
# --------------------------------------------------------------------------- #
s = new_slide("5 · KIỂM TOÁN CƠ CHẾ", "5.1 Vì sao phép trừ γ không đổi gì",
              "Đây là lập luận chính của kiểm toán, ba công thức. Một: softmax bất biến theo phép dịch. Nếu trừ cùng một hằng số gamma khỏi mọi logit của một query thì softmax không đổi, trong số học chính xác. "
              "Hai: trong fp16 thì phép trừ không còn là phép dịch chính xác, vì lưới số học ở mức mười nghìn có bước 8: thứ sống sót là phép làm tròn về fp16. "
              "Ba: tách hiệu ứng 5,03 điểm thành hai phần, hợp nhất hai nhánh khoảng 2,2 và làm tròn fp16 khoảng 2,8. Một biến thể chỉ làm tròn mà không trừ gamma tương đương Fox theo kiểm định TOST, và chọn head ngẫu nhiên chỉ kém 0,49. "
              "Phát biểu này chỉ cho LLaVA-1.5, và không có nghĩa là hiệu ứng chỉ là làm tròn, vì bỏ qua phần hợp nhất.")
y = 1.95
for name, note in (("f_shift", "Softmax bất biến theo phép dịch: trừ γ khỏi mọi key của một query không đổi gì"),
                   ("f_cast", "Cái còn lại là phép cast về fp16 (lưới ULP = 8,0 ở γ = 10⁴)"),
                   ("f_decomp", "Tách hiệu ứng POPE-Adversarial của Fox (LLaVA-1.5, sampling, 10 seed)")):
    add_text(s, 0.89, y, 11.5, 0.4, [note], size=17, color=INK, after=0)
    h = formula(s, name, 0.89, y + 0.45, 11.0, scale=1.5, align="center")
    y += 0.45 + h + 0.3
add_card(s, 0.89, 6.1, 11.56, 0.7, STRIP)
add_text(s, 1.14, 6.14, 11.1, 0.62,
         [[("Không nói: ", {"bold": True}), ("“hiệu ứng chỉ là làm tròn” (bỏ qua hợp nhất hai nhánh); kết luận chỉ cho LLaVA-1.5.", {})]],
         size=16, anchor=MSO_ANCHOR.MIDDLE, after=0)

# --------------------------------------------------------------------------- #
# 5.2  heads, layers, gate
# --------------------------------------------------------------------------- #
s = new_slide("5 · KIỂM TOÁN CƠ CHẾ", "5.2 Head, layer và cổng JSD",
              "Ba thành phần còn lại của lời giải thích. Về head: chọn head theo chẩn đoán hay ngẫu nhiên gần như không khác, nên lập luận head rủi ro tạo đường tắt từ system prompt không được ủng hộ; bỏ hẳn system prompt thì mức tăng còn lớn hơn, cộng 4,37 so với cộng 3,33. "
              "Về layer: toàn bộ hiệu ứng nằm trong sáu layer đầu, nhưng không layer đơn lẻ nào là cần thiết; danh tính layer có ý nghĩa, tức hai bộ layer khác nhau cho hiệu ứng khác nhau. "
              "Về cổng JSD: trên POPE cổng gần như không hoạt động, chế độ dynamic chỉ hơn baseline 0,02. Trên CHAIR thứ tự trong Table 14 của paper bị đảo: chiến lược fixed, mà paper xếp cuối, cho CHAIR_S thấp nhất, 32,2 so với 46,8 của hybrid. "
              "Khi đọc kết quả này cần xem cả recall, vì caption ngắn đi cũng làm CHAIR_S giảm.")
cols = (("Head", "Chọn head ngẫu nhiên gần bằng head chẩn đoán (kém 0,49 trên 5,03). Bỏ system prompt thì mức tăng còn lớn hơn (+4,37 so với +3,33): lập luận “system prompt là gốc đường tắt” không được ủng hộ."),
        ("Layer", "Toàn bộ hiệu ứng nằm trong sáu layer đầu, nhưng không layer đơn lẻ nào là cần thiết. Danh tính layer có ý nghĩa: hai bộ layer khác nhau cho hiệu ứng khác nhau."),
        ("Cổng JSD", "Trên POPE gần như không hoạt động (dynamic chỉ +0,02 so với baseline). Trên CHAIR thứ tự Table 14 bị đảo: fixed (CHAIR_S 32,2) thấp hơn hybrid (46,8); cần xem cả recall."))
for k, (head, body) in enumerate(cols):
    x = 0.89 + k * 3.92
    add_card(s, x, 2.05, 3.72, 4.6)
    add_text(s, x + 0.25, 2.2, 3.3, 0.5, [head], size=24, bold=True, color=BLUE, after=0)
    add_text(s, x + 0.25, 2.85, 3.25, 3.7, [body], size=17, color=NAVY, after=0)

# --------------------------------------------------------------------------- #
# 5.2b  figures 8 and 19
# --------------------------------------------------------------------------- #
s = new_slide("5 · KIỂM TOÁN CƠ CHẾ", "5.2 Hai tuyên bố của paper, hai kết quả của nhóm",
              "Hình bên trái, Figure 8 của paper: chọn head theo chẩn đoán tốt hơn chọn ngẫu nhiên. Nhóm đo ở cấu hình mặc định: head ngẫu nhiên chỉ kém 0,49 trên tổng 5,03, và ở K lớn thì head ngẫu nhiên còn hơn head chẩn đoán ở K nhỏ, nên hiệu ứng đến từ số head bị sửa. "
              "Hình bên phải, Figure 19: bỏ cổng JSD làm suy giảm văn bản sinh ra. Nhóm đo: trên POPE cổng gần như không hoạt động, và trên CHAIR thứ tự trong Table 14 bị đảo: chiến lược fixed cho CHAIR_S thấp nhất. Khi đọc cần xem cả recall.")
fig(s, 8, 0.89, 1.95, 5.6, 3.0, "hiệu của head chẩn đoán trừ head ngẫu nhiên theo K")
caption(s, 0.89, 4.95, 5.6, "Hình 8 của paper: head chẩn đoán hơn head ngẫu nhiên")
add_text(s, 0.89, 5.4, 5.6, 1.3, [[("Nhóm đo: ", {"bold": True}), ("head ngẫu nhiên chỉ kém 0,49 trên 5,03.", {})]], size=16, color=NAVY, after=0)
fig(s, 19, 6.95, 1.95, 5.5, 3.6, "ví dụ caption: giải mã không có cổng JSD mất thông tin ngữ cảnh, Fox đúng")
caption(s, 6.95, 5.55, 5.5, "Hình 19 của paper: vai trò của cổng JSD")
add_text(s, 6.95, 5.95, 5.5, 0.9, [[("Nhóm đo: ", {"bold": True}), ("trên POPE cổng gần như không hoạt động; thứ tự Table 14 trên CHAIR bị đảo.", {})]], size=16, color=NAVY, after=0)

# --------------------------------------------------------------------------- #
# 6  limits
# --------------------------------------------------------------------------- #
s = new_slide("6 · HẠN CHẾ VÀ BẤT KHẢ THI", "6 Hạn chế và bất khả thi",
              "Hạn chế của nhóm, bên trái. Mọi kết luận về cơ chế là cho LLaVA-1.5; InstructBLIP dùng một bản copy thứ hai của phần can thiệp nên là phương pháp khác. Chưa chạy được môi trường gốc của paper, transformers 4.29, nên chưa so được token với token. "
              "Các baseline VCD, SID, CausalMM do nhóm tự cài hoặc chạy lại, nên không so công bằng với paper gốc. Paper dùng tám A100, nhóm dùng hai T4. Nhiều kết quả chỉ có ba seed. "
              "Bên phải là những mục bất khả thi: lý do là thiếu thông tin, không phải thiếu code. Tập ảnh CHAIR không được nêu tên. Các cờ VCD và ICD trong bản phát hành là code chết. Định nghĩa của Table 13 tự mâu thuẫn. Giám khảo GPT-4V đã ngừng.")
add_text(s, 0.89, 2.0, 5.7, 0.5, ["Hạn chế"], size=26, bold=True, after=0)
add_text(s, 0.89, 2.65, 5.6, 4.1,
         ["Kết luận cơ chế chỉ cho LLaVA-1.5",
          "Chưa chạy môi trường gốc (transformers 4.29): chưa so token với token",
          "VCD, SID, CausalMM do nhóm tự cài hoặc chạy lại: không so công bằng với paper",
          "8×A100 (paper) so với 2×T4 fp16 (nhóm)",
          "Nhiều kết quả chỉ có 3 seed"], size=18, bullet=True, after=8)
ln = s.shapes.add_connector(1, Inches(6.75), Inches(2.0), Inches(6.75), Inches(6.4))
ln.line.color.rgb = rgb("C9CCC8")
add_text(s, 7.0, 2.0, 5.4, 0.5, ["Bất khả thi (thiếu thông tin)"], size=26, bold=True, after=0)
add_text(s, 7.0, 2.65, 5.45, 4.1,
         ["CHAIR tuyệt đối: 500 ảnh không được nêu tên",
          "Hàng VCD, ICD của Table 1: cờ trong bản phát hành là code chết",
          "SID, CausalMM trên InstructBLIP: không có code tham chiếu",
          "Table 13: định nghĩa trong paper tự mâu thuẫn",
          "Table 5 và Figure 6: giám khảo GPT-4V đã ngừng"], size=18, bullet=True, after=8)

# --------------------------------------------------------------------------- #
# 7  conclusion
# --------------------------------------------------------------------------- #
s = new_slide("7 · KẾT LUẬN", "7 Kết luận",
              "Ba thông điệp. Một: hiệu ứng của Fox trên POPE tái lập được trên LLaVA-1.5, cộng 5,03 so với 5,16 của paper trên mười seed. "
              "Hai: lời giải thích nhân quả của paper không đứng vững. Phần can thiệp attention tương đương một phép cast logit về fp16 và không phụ thuộc head được chọn; hợp nhất hai nhánh một mình đã cho khoảng 2,2. "
              "Ba: hiệu ứng không phổ quát. Trên Qwen3-VL với câu lệnh một từ, MathVista, và Shikra, nhóm không thấy lợi ích hoặc thấy ngược dấu. "
              "Nhóm nhấn mạnh các phát biểu này có giới hạn: một họ mô hình cho phần cơ chế, nhiều kết quả ba seed.")
msgs = (("1", "Tái lập được hiệu ứng", "Fox +5,03 so với +5,16 trên POPE-Adversarial của LLaVA-1.5 (10 seed)"),
        ("2", "Lời giải thích không đứng vững", "Phần can thiệp ≈ cast logit fp16, không phụ thuộc head; hợp nhất một mình +2,2"),
        ("3", "Hiệu ứng không phổ quát", "Qwen3-VL (câu lệnh một từ), MathVista, Shikra: không có lợi ích hoặc ngược dấu"))
for k, (n, head, body) in enumerate(msgs):
    y = 2.05 + k * 1.55
    add_card(s, 0.89, y, 11.56, 1.35)
    add_badge(s, 1.15, y + 0.4, n, d=0.55)
    add_text(s, 2.0, y + 0.12, 10.2, 0.5, [head], size=24, bold=True, after=0)
    add_text(s, 2.0, y + 0.68, 10.2, 0.6, [body], size=18, color=INK, after=0)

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
# appendix figures
# --------------------------------------------------------------------------- #
REF_NEW = len(prs.slides) - N_ORIG
page_no[0] += 1                    # the closing slide takes this slot, so appendix page numbers match slide positions
APPX = ((6, "Đánh giá hỗ trợ bởi GPT-4V trên ba backbone", "điểm ACC và Detail của Baseline, VCD, SID, OPERA, Fox trên LLaVA, InstructBLIP, Shikra"),
        (9, "Độ nhạy theo k, τ_JS và β trên LLaVA-1.5", "CHAIR_S, CHAIR_I và F1 theo k, τ_JS và β so với Sampling"),
        (10, "So sánh mô tả ảnh: LLaVA, VCD và Fox", "caption của ba phương pháp cho cùng một ảnh; chữ đỏ là ảo giác"),
        (12, "Ảo giác không do giảm khối lượng chú ý thị giác toàn cục", "phân bố khối lượng chú ý thị giác của mẫu đúng và mẫu ảo giác"),
        (13, "Độ tin cậy vào system prompt tách mẫu ảo giác khỏi mẫu đúng", "đường ROC với tail=32 (AUC 0,7626) và tail=1 (AUC 0,8226)"),
        (14, "Chẩn đoán mức mẫu và độ thưa của điểm rủi ro chung", "đường PR, ΔAUC của 32 head đầu và ROC AUC theo top-K"),
        (15, "Biến đổi cấu trúc ở mức head sau can thiệp logit", "bốn ví dụ: chú ý thị giác và độ tin cậy vào system prompt trước và sau can thiệp"),
        (16, "Độ nhạy tham số trên InstructBLIP", "CHAIR_S, CHAIR_I và F1 theo k, τ_JS và β"),
        (17, "Độ nhạy tham số trên Shikra", "CHAIR_S, CHAIR_I và F1 theo k, τ_JS và β"),
        (18, "MME trên Shikra", "điểm theo tập con trên Shikra: Sampling, VCD, ICD, SID, Fox"),
        (20, "Ví dụ định tính trên LLaVA-1.5", "LLaVA-1.5 (Sampling) và Fox mô tả cùng một ảnh; chữ đỏ là ảo giác"),
        (21, "Ví dụ định tính trên InstructBLIP", "InstructBLIP (Sampling) và Fox mô tả cùng một ảnh; chữ đỏ là ảo giác"),
        (22, "Ví dụ định tính trên Shikra", "Shikra (Sampling) và Fox mô tả cùng một ảnh; chữ đỏ là ảo giác"))
for k, (n, title, descr) in enumerate(APPX, 1):
    s = new_slide("PHỤ LỤC · HÌNH TRONG PAPER", f"Phụ lục A.{k}  Hình {n} của paper",
                  f"Figure {n} của paper (Fox, ICML 2026): {title}. Hình dùng làm tài liệu bổ sung; số liệu của nhóm ở các phần chính.")
    fig(s, n, 0.89, 1.95, 11.56, 4.4, descr)
    caption(s, 0.89, 6.4, 11.56, f"Hình {n}: {title}", size=14)

# --------------------------------------------------------------------------- #
# closing slide
# --------------------------------------------------------------------------- #
for shp in SRC["thanks"].shapes:
    if shp.name == "Footer":
        shp.text_frame.paragraphs[1].runs[0].text = "CS2229 · Tái lập và kiểm toán Fox (ICML 2026)"

# --------------------------------------------------------------------------- #
# table of contents
# --------------------------------------------------------------------------- #
toc = SRC["toc"]
for shp in list(toc.shapes):
    if shp.name.startswith("TextBox"):
        shp._element.getparent().remove(shp._element)
    elif shp.name == "Text 44":
        shp.text_frame.paragraphs[0].runs[0].text = "CS2229 · Fox"
for col, items in ((0.89, SECTIONS[:3]), (7.1, SECTIONS[3:])):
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
toc.notes_slide.notes_text_frame.text = (
    "Bài trình bày gồm bảy phần: bối cảnh và mục tiêu, phương pháp của paper, thiết lập tái lập, kết quả tái lập, "
    "kiểm toán cơ chế, hạn chế, và kết luận. Phần bốn và năm là đóng góp riêng của nhóm, nên nhóm dành thời gian ở đó.")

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
