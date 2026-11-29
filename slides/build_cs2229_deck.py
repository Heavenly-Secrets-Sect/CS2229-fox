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
    return s


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
D1 = P.build()
SECTIONS = [
    ("1  Bối cảnh và mục tiêu", [("1.1  Ảo giác ở LVLM", "3"), ("1.2  Fox: ý tưởng của paper", "4"),
                                 ("1.3  Mục tiêu của đồ án", "5")]),
    ("2  Phương pháp của paper", [("2.1  Chẩn đoán head rủi ro", "6"), ("2.2  Can thiệp và hợp nhất hai nhánh", "7")]),
    ("3  Thiết lập tái lập", [("3.1  Benchmark và độ đo", "8"), ("3.2  Thiết lập và quy trình kiểm chứng", "9")]),
    ("4  Kết quả tái lập", [("4.1  POPE và CHAIR trên LLaVA-1.5", "10–11"), ("4.2  Các backbone khác", "12"),
                            ("4.3  MME, MMBench, MathVista", "13")]),
    ("5  Kiểm toán cơ chế", [("5.1  Phần can thiệp ≈ cast logit fp16", "14"), ("5.2  Head, layer, cổng JSD", "15")]),
    ("6  Hạn chế và bất khả thi", [("", "16")]),
    ("7  Kết luận", [("", "17")]),
    ("Tài liệu tham khảo", [("", "18")]),
]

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
        pg = subs[0][1] if len(subs) == 1 and not subs[0][0] else ""
        add_text(toc, col, y, 4.7, 0.36, [head], size=22, bold=True, after=0)
        if pg:
            add_text(toc, col + 4.25, y, 1.3, 0.36, [pg], size=18, color=INK, align=PP_ALIGN.RIGHT, after=0)
        y += 0.40
        for sub, pgn in subs:
            if not sub:
                continue
            add_text(toc, col + 0.4, y, 4.1, 0.34, [sub], size=16, color=INK, after=0)
            add_text(toc, col + 4.25, y, 1.3, 0.34, [pgn], size=16, color=INK, align=PP_ALIGN.RIGHT, after=0)
            y += 0.31
        y += 0.12
toc.notes_slide.notes_text_frame.text = (
    "Bài trình bày gồm bảy phần: bối cảnh và mục tiêu, phương pháp của paper, thiết lập tái lập, kết quả tái lập, "
    "kiểm toán cơ chế, hạn chế, và kết luận. Phần bốn và năm là đóng góp riêng của nhóm, nên nhóm dành thời gian ở đó.")

# --------------------------------------------------------------------------- #
# 1.1  hallucination
# --------------------------------------------------------------------------- #
s = new_slide("1 · BỐI CẢNH VÀ MỤC TIÊU", "1.1 Ảo giác ở mô hình thị giác–ngôn ngữ",
              "Mô hình thị giác–ngôn ngữ, gọi tắt là LVLM, nhận một ảnh và một câu hỏi rồi trả lời bằng chữ. Vấn đề là ảo giác "
              "đối tượng: mô hình nói có một vật thể mà ảnh không có. Ví dụ ảnh này không có xe nhưng mô hình trả lời có. "
              "Có hai cách đo. POPE hỏi có hoặc không về từng vật thể, đo bằng accuracy và F1. CHAIR cho mô hình mô tả ảnh rồi đếm "
              "bao nhiêu vật thể trong lời mô tả không có trong ảnh. Cả hai đều thấp hơn là tốt hơn với CHAIR, cao hơn là tốt hơn với POPE.")
add_box(s, 0.89, 2.05, 3.0, 1.5, ["Ảnh", "bàn có cốc và đĩa,", "không có xe"], size=18)
add_arrow(s, 4.0, 2.6)
add_box(s, 4.6, 2.05, 3.0, 1.5, ["LVLM", "(LLaVA-1.5)"], fill=STRIP, size=20, bold=True)
add_arrow(s, 7.7, 2.6)
add_box(s, 8.3, 2.05, 4.15, 1.5, ["“Is there a car in the image?”", [("→  Yes", {"bold": True, "color": "B3261E", "size": 24})]],
        fill="FBE9E7", size=18)
add_text(s, 0.89, 3.75, 11.56, 0.5, ["Ảo giác đối tượng: mô hình nêu vật thể mà ảnh không có."], size=22, color=INK, after=0)
for k, (head, body) in enumerate((("POPE", "Hỏi có hoặc không về từng vật thể. 3 split (random, popular, adversarial) × 3000 câu. Đo accuracy và F1: càng cao càng tốt."),
                                  ("CHAIR", "Mô hình mô tả ảnh, đếm vật thể bịa. 500 ảnh COCO. CHAIR_S (theo câu) và CHAIR_I (theo vật thể): càng thấp càng tốt."))):
    x = 0.89 + k * 5.9
    add_card(s, x, 4.45, 5.66, 2.15)
    add_text(s, x + 0.25, 4.6, 5.2, 0.5, [head], size=24, bold=True, color=BLUE, after=0)
    add_text(s, x + 0.25, 5.15, 5.2, 1.4, [body], size=18, color=NAVY, after=0)

# --------------------------------------------------------------------------- #
# 1.2  Fox idea
# --------------------------------------------------------------------------- #
s = new_slide("1 · BỐI CẢNH VÀ MỤC TIÊU", "1.2 Fox: ý tưởng của paper",
              "Paper Fox, ICML 2026, nói rằng ảo giác xuất hiện vì một số attention head cụ thể ở các bước giải mã quan trọng tách khỏi "
              "bằng chứng thị giác và bám vào tiên nghiệm ngôn ngữ neo ở system prompt. Đây là chuỗi nhân quả paper đề xuất, ở hàng trên. "
              "Từ đó Fox làm ba bước, ở hàng dưới: chẩn đoán head rủi ro, can thiệp vào attention logit của các head đó, rồi hợp nhất hai nhánh giải mã "
              "bằng một cổng dựa trên độ phân kỳ Jensen-Shannon. Fox không huấn luyện lại mô hình.")
chain = ["System prompt\n(tiên nghiệm ngôn ngữ)", "Một số head “rủi ro”", "Đường tắt: bám tiên nghiệm,\nbỏ qua ảnh", "Ảo giác"]
for k, txt in enumerate(chain):
    x = 0.89 + k * 3.0
    add_box(s, x, 2.0, 2.45, 1.2, txt.split("\n"), fill=("FBE9E7" if k == 3 else CARD), size=16, bold=(k == 3))
    if k < 3:
        add_arrow(s, x + 2.5, 2.4, 0.42, 0.34)
add_text(s, 0.89, 3.35, 11.56, 0.4, ["Fox cắt đường tắt đó bằng ba bước, không huấn luyện lại mô hình:"], size=20, color=INK, after=0)
steps = (("1", "Chẩn đoán", "Chấm điểm từng head bằng độ tập trung thị giác và khối lượng chú ý lên system prompt"),
         ("2", "Can thiệp", "Trừ một hằng số lớn γ vào attention logit của các head rủi ro, tại các bước quan trọng"),
         ("3", "Hợp nhất", "Cổng JSD trộn hai nhánh (có và không can thiệp) tùy mức đồng thuận"))
for k, (n, head, body) in enumerate(steps):
    x = 0.89 + k * 3.97
    add_card(s, x, 3.9, 3.72, 2.75)
    add_badge(s, x + 0.22, 4.08, n)
    add_text(s, x + 0.85, 4.1, 2.7, 0.5, [head], size=22, bold=True, after=0)
    add_text(s, x + 0.25, 4.8, 3.25, 1.8, [body], size=17, color=INK, after=0)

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
              "Bước một của Fox là chọn head nào cần can thiệp. Mỗi head ở mỗi layer có hai đại lượng: độ tập trung thị giác, đo bằng entropy của phân bố chú ý lên "
              "các token ảnh, và khối lượng chú ý lên system prompt. Điểm rủi ro là tích của hai đại lượng. Fox giữ phần top-k head có điểm cao nhất, k bằng 0,45 với LLaVA-1.5. "
              "Chỉ các layer sớm đến giữa được xét: paper nói layer 2 đến 13, code phát hành dùng layer 2 đến 15. Và chỉ can thiệp tại các bước giải mã quan trọng. "
              "Hình bên phải minh họa: mỗi ô là một head, ô đỏ là head được chọn.")
add_text(s, 0.89, 2.0, 6.6, 4.8,
         ["Mỗi head (layer l, head h) có hai đại lượng: H_vis, độ tập trung của chú ý lên token ảnh; và m_sys, khối lượng chú ý lên system prompt",
          [("Điểm rủi ro  S = m_sys · H_vis", {"bold": True, "color": BLUE})],
          "Giữ top-k head theo điểm (k = 0,45 với LLaVA-1.5)",
          "Chỉ xét layer sớm đến giữa: paper nêu 2–13, code phát hành dùng 2–15",
          "Chỉ can thiệp tại các bước quan trọng (truy vấn x_last và y_(t−1))"],
         size=19, bullet=True, after=10)
gx, gy, cell = 8.1, 2.2, 0.36
red = {(1, 2), (2, 5), (3, 1), (3, 6), (4, 3), (5, 6), (6, 2), (0, 4), (5, 0), (6, 5)}
for r_ in range(8):
    for c_ in range(8):
        sq = add_card(s, gx + c_ * (cell + 0.04), gy + r_ * (cell + 0.04), cell, cell,
                      fill=("B3261E" if (r_, c_) in red else "C9D3E6"), shape=MSO_SHAPE.RECTANGLE)
add_text(s, 8.0, 5.4, 4.5, 0.9, ["Mỗi ô là một head ở một layer;", "ô đỏ là head được chọn để can thiệp"], size=15, color=INK, align=PP_ALIGN.CENTER, after=0)

# --------------------------------------------------------------------------- #
# 2.2  intervene + fuse
# --------------------------------------------------------------------------- #
s = new_slide("2 · PHƯƠNG PHÁP CỦA PAPER", "2.2 Can thiệp và hợp nhất hai nhánh",
              "Bước hai và ba. Tại mỗi bước giải mã, Fox sinh hai phân bố. Nhánh quan sát P_obs là mô hình chạy bình thường. Nhánh can thiệp P_do là khi trừ một hằng số lớn gamma, "
              "khoảng mười nghìn, vào attention logit của các head rủi ro. Paper giải thích rằng khi logit bị đẩy vào vùng bão hòa của số học hữu hạn, đóng góp của head đó bị loại. "
              "Hai phân bố được so sánh bằng độ phân kỳ Jensen-Shannon d_t trên tập ứng viên đã cắt đuôi. Nếu hai nhánh đồng thuận thì khuếch đại tín hiệu can thiệp; nếu bất đồng thì điều chỉnh bảo thủ. "
              "Siêu tham số mặc định: alpha 2, beta 0,1, tau JSD 0,2.")
add_box(s, 0.89, 2.0, 3.7, 1.35, [[("P_obs", {"bold": True, "size": 22})], "mô hình chạy bình thường"], size=17)
add_box(s, 0.89, 3.6, 3.7, 1.35, [[("P_do", {"bold": True, "size": 22})], "trừ γ ≈ 10⁴ vào logit", "của head rủi ro"], size=17)
add_arrow(s, 4.7, 2.5, 0.5, 0.42)
add_arrow(s, 4.7, 4.05, 0.5, 0.42)
add_box(s, 5.3, 2.55, 3.65, 1.85, [[("d_t = JSD(P_obs ‖ P_do)", {"bold": True, "size": 18})], "trên tập ứng viên", "đã cắt đuôi (β = 0,1)"], fill=STRIP, size=16)
add_arrow(s, 9.05, 3.2, 0.5, 0.42)
add_box(s, 9.65, 2.55, 2.8, 1.85, [[("Cổng", {"bold": True, "size": 22})], "đồng thuận: khuếch đại", "bất đồng: bảo thủ"], size=15)
add_card(s, 0.89, 5.35, 11.56, 1.2, STRIP)
add_text(s, 1.14, 5.42, 11.1, 1.05,
         [[("Siêu tham số mặc định: ", {"bold": True}), ("α = 2 · β = 0,1 · τ_JS = 0,2 · γ ≈ 10⁴ · k = 0,45 (LLaVA-1.5)", {})],
          "Không huấn luyện lại; mỗi bước giải mã chạy hai nhánh nên chậm hơn khoảng 2 lần (paper 1,87×, nhóm đo 2,03×)"],
         size=17, anchor=MSO_ANCHOR.MIDDLE, after=4)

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
# closing slide
# --------------------------------------------------------------------------- #
for shp in SRC["thanks"].shapes:
    if shp.name == "Footer":
        shp.text_frame.paragraphs[1].runs[0].text = "CS2229 · Tái lập và kiểm toán Fox (ICML 2026)"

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
lst.append(closing)
out = os.path.join(HERE, "CS2229_draft_raw.pptx")
prs.save(out)
print("saved", out, "slides:", len(prs.slides))
