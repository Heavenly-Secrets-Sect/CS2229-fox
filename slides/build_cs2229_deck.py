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
NOTES = {
    "1.1 Phát biểu bài toán": "• Đầu vào X = (X_vis, X_sys, X_txt)\n• Đầu ra Y = {y_1..y_L}, P(y_t | X, y_<t) = Softmax(F_θ(X, y_<t))\n• Ảo giác đối tượng: ∃ o ∈ Obj(Y), o ∉ Obj(X_vis)\n• Hình 11: ví dụ POPE, LLaVA / InstructBLIP / Shikra trả lời có, Fox trả lời không",
    "1.2 Fox: ý tưởng của paper": "• Fig 1a: bằng chứng ngược giả định cường độ chú ý ảnh quá thấp\n• Fig 1b: đường tắt bệnh lý, đỉnh chú ý ở system prompt\n• Fig 1c: can thiệp có chọn lọc vào các head rủi ro thay vì tăng chú ý thô\n• Fig 2: mô hình nhân quả X_sys → H_R → Y; Fox áp do(H_R)",
    "2.1 Chẩn đoán head rủi ro": "• Eq 2: m_sys = khối lượng chú ý lên token system prompt, trung bình trên tập query Q\n• Eq 3: H_vis = entropy của chú ý chuẩn hóa trên token ảnh\n• Eq 4: S = m_sys · H_vis\n• Chọn top-k head theo S (k = 0,45 ở LLaVA-1.5), layer sớm đến giữa, tại x_last và y_(t−1)",
    "2.1 Bằng chứng của paper cho chẩn đoán": "• Fig 3: ROC của S, AUC ≈ 0,818; phân bố S của mẫu đúng và mẫu ảo giác\n• Fig 7: độ mạnh chẩn đoán của H_vis theo layer; khung đỏ là vùng can thiệp",
    "2.2 Tổng quan Fox": "• Fig 4, ba bước: (1) chẩn đoán nút rủi ro, (2) can thiệp logit bằng bão hòa số học, (3) giải mã thích nghi\n• Eq 1: Y_final ~ Softmax(f_gate(z_obs, z_do))",
    "2.3 Can thiệp và hợp nhất hai nhánh": "• Eq 5: L̃ = Π_dtype(L − γ) cho head thuộc H_R, giữ nguyên head khác; Ã = Softmax(L̃)\n• Eq 6: d_t = JSD(P_obs ‖ P_do) trên tập ứng viên V_t (ngưỡng β)\n• Eq 7: λ_t = α nếu d_t < τ_JS, ngược lại d_t\n• z_final = z_obs + λ_t · z_do\n• Mặc định α = 2, β = 0,1, τ_JS = 0,2, γ ≈ 10⁴; paper báo chi phí 1,87×",
    "3.1 Benchmark và độ đo": "• POPE: 3 split (random, popular, adversarial), Accuracy và F1\n• CHAIR: CHAIR_S, CHAIR_I, 500 ảnh COCO val2014\n• MME, MMBench, MathVista\n• Backbone: LLaVA-1.5, InstructBLIP, Shikra; Qwen3-VL, InternVL3 ở Table 10",
    "3.1 Độ đo dưới dạng công thức": "• POPE: (I, q_o) ↦ ŷ ∈ {Yes, No}; Acc, F1\n• CHAIR_S = số caption có vật thể bịa / số caption\n• CHAIR_I = số vật thể bịa / số vật thể được nêu",
    "4.1 POPE trên LLaVA-1.5 (Table 1)": "• Paper vs Ours, từng split\n• Fox − Sampling (Adversarial): paper +5,16, ours +5,03\n• Nền ô: xanh lệch ≤ 1 điểm, vàng ≤ 3, đỏ hơn\n• VCD, ICD, CausalMM, SID: Ours do nhóm tự cài hoặc chạy lại",
    "4.1 CHAIR trên LLaVA-1.5 (Table 2)": "• Fox: CHAIR_S 46,82 (Ours) so với 46,40 (paper)\n• Sampling: 53,96 so với 57,60; hiệu ứng −6,98 so với −11,20\n• Tập 500 ảnh của paper không nêu tên; năm lần rút ảnh cho CHAIR_S dịch 5,20 điểm",
    "4.2 Các backbone khác (Table 1, 10)": "• Hiệu ứng Fox − Sampling, POPE-Adversarial\n• LLaVA-1.5 và InstructBLIP cùng dấu với paper; Shikra ngược dấu\n• Qwen3-VL: câu lệnh trả lời một từ\n• InternVL3: câu hỏi trần",
    "4.3 MME, MMBench và MathVista": "• MME: fox off − Fox = +58,4 (10 seed)\n• MMBench: Fox − Sampling +0,36 (paper +0,7); CircularEval đang chạy thêm seed\n• MathVista: −0,94 (paper +0,63)",
    "4.3 MME (Figure 5)": "• Fig 5: điểm MME theo tập con trên LLaVA-1.5 và InstructBLIP\n• Ours: bộ chấm MME tự viết; fox off − Fox = +58,4",
    "5.1 Ablation: chọn head và cổng JSD": "• Fig 8: head chẩn đoán hơn head ngẫu nhiên theo K (ΔMean Acc, ΔMean F1)\n• Fig 19: bỏ cổng JSD làm mất thông tin ngữ cảnh trong caption\n• Ours: head ngẫu nhiên kém 0,49 trên +5,03",
    "5.2 Độ nhạy siêu tham số": "• Fig 9: CHAIR_S, CHAIR_I, F1 theo k, τ_JS, β trên LLaVA-1.5\n• Fig 16, 17: InstructBLIP và Shikra (phụ lục)",
    "6 Kết luận": "• Chẩn đoán head rủi ro bằng S = m_sys · H_vis\n• Can thiệp logit bằng bão hòa, không huấn luyện lại\n• Hợp nhất hai nhánh bằng cổng JSD\n• Kết quả trên POPE, CHAIR, MME",
}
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
    s.notes_slide.notes_text_frame.text = NOTES.get(title, notes)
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
    ("1  Bối cảnh và bài toán", [("1.1  Phát biểu bài toán", "1.1"), ("1.2  Fox: ý tưởng của paper", "1.2")]),
    ("2  Phương pháp", [("2.1  Chẩn đoán head rủi ro", "2.1"), ("2.2  Tổng quan Fox", "2.2"),
                        ("2.3  Can thiệp và hợp nhất hai nhánh", "2.3")]),
    ("3  Thiết lập thí nghiệm", [("3.1  Benchmark và độ đo", "3.1")]),
    ("4  Kết quả thực nghiệm", [("4.1  POPE và CHAIR trên LLaVA-1.5", "4.1"), ("4.2  Các backbone khác", "4.2"),
                                ("4.3  MME, MMBench, MathVista", "4.3")]),
    ("5  Phân tích và ablation", [("5.1  Chọn head và cổng JSD", "5.1"), ("5.2  Độ nhạy siêu tham số", "5.2")]),
    ("6  Kết luận", [("", "6")]),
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
        shp.text_frame.paragraphs[0].runs[0].text = "FOX: DISMANTLING PATHOLOGICAL SHORTCUTS"
        shp.text_frame.paragraphs[1].runs[0].text = "GIẢM ẢO GIÁC CHO LVLM  ·  ICML 2026"
    elif shp.name == "Team":
        ps = shp.text_frame.paragraphs
        ps[0].runs[1].text = "[Giảng viên hướng dẫn]"
        ps[1].runs[1].text = "Nguyễn Tuấn Kiệt  ·  MSHV 26848106"
        ps[2].runs[0].text = "\t\t\t[Thành viên 2]  ·  MSHV [..........]"
cov.notes_slide.notes_text_frame.text = "Fox (ICML 2026): khung nhân quả giảm ảo giác đối tượng cho LVLM, không huấn luyện lại."

# --------------------------------------------------------------------------- #
# 1.1  problem formulation
# --------------------------------------------------------------------------- #
s = new_slide("1 · BỐI CẢNH VÀ BÀI TOÁN", "1.1 Phát biểu bài toán",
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
s = new_slide("1 · BỐI CẢNH VÀ BÀI TOÁN", "1.2 Fox: ý tưởng của paper",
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
add_text(s, 0.89, 6.1, 11.56, 0.7, ["Fig 3: S tách mẫu ảo giác khỏi mẫu đúng (AUC ≈ 0,818). Fig 7: H_vis có tín hiệu theo layer; khung đỏ là vùng can thiệp."],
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
         [[("Mặc định: ", {"bold": True}), ("α = 2 · β = 0,1 · τ_JS = 0,2 · γ ≈ 10⁴ · k = 0,45 (LLaVA-1.5) · không huấn luyện lại, chậm hơn ~2 lần (paper 1,87×; Ours 2,03×)", {})]],
         size=15, anchor=MSO_ANCHOR.MIDDLE, after=0)

# --------------------------------------------------------------------------- #
# 3.1  benchmarks
# --------------------------------------------------------------------------- #
s = new_slide("3 · THIẾT LẬP THÍ NGHIỆM", "3.1 Benchmark và độ đo",
              "Nhóm dùng năm benchmark. POPE và CHAIR là hai benchmark chính của paper, ở Table 1, 2, 8 và 9. MME, MMBench và MathVista xuất hiện ở các hình và Table 11. "
              "Với MMBench nhóm báo cả CircularEval, trong đó mỗi câu được hỏi một lần cho mỗi phép xoay thứ tự đáp án và chỉ tính đúng khi đúng cả các lần. Với MathVista nhóm chỉ dùng tập trắc nghiệm 500 câu, "
              "vì bộ chấm chính thức cần một mô hình ngôn ngữ để trích đáp án; đây là một deviation đã khai.")
rows = [["Benchmark", "Nhiệm vụ", "Độ đo", "Quy mô"],
        ["POPE", "Hỏi có/không về từng vật thể", "Accuracy, F1 (cao hơn tốt hơn)", "3 split × 3000 câu"],
        ["CHAIR", "Mô tả ảnh, đếm vật thể bịa", "CHAIR_S, CHAIR_I (thấp hơn tốt hơn)", "500 ảnh COCO val2014"],
        ["MME", "Câu hỏi có/không, 14 nhiệm vụ", "Điểm Perception, Cognition", "Existence, Count, Position, Color"],
        ["MMBench", "Trắc nghiệm nhiều lĩnh vực", "Accuracy; CircularEval", "dev: 4377 câu"],
        ["MathVista", "Trắc nghiệm toán và hình", "Accuracy", "500 câu trắc nghiệm"]]
add_table(s, 0.89, 2.05, 11.56, [1.6, 3.6, 3.6, 2.76], rows, size=16, row_h=0.62, name="Bảng benchmark")
add_text(s, 0.89, 5.95, 11.56, 0.9, [[("Backbone: ", {"bold": True}), ("LLaVA-1.5, InstructBLIP, Shikra (Qwen3-VL, InternVL3 ở Table 10)", {})], [("Baseline: ", {"bold": True}), ("Sampling, VCD, ICD, OPERA, CausalMM, SID", {})]],
         size=17, color=INK, after=4)

# --------------------------------------------------------------------------- #
# 3.1b  metrics as formulas
# --------------------------------------------------------------------------- #
s = new_slide("3 · THIẾT LẬP THÍ NGHIỆM", "3.1 Độ đo dưới dạng công thức",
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
# 4.1  POPE
# --------------------------------------------------------------------------- #
s = new_slide("4 · KẾT QUẢ THỰC NGHIỆM", "4.1 POPE trên LLaVA-1.5 (Table 1)",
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
s = new_slide("4 · KẾT QUẢ THỰC NGHIỆM", "4.1 CHAIR trên LLaVA-1.5 (Table 2)",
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
           ("Tập 500 ảnh của paper không nêu tên: CHAIR_S dịch 5,20 điểm giữa các lần rút ảnh.", {"color": GREY, "size": 14})]], size=17, after=0)

# --------------------------------------------------------------------------- #
# 4.2  other backbones
# --------------------------------------------------------------------------- #
s = new_slide("4 · KẾT QUẢ THỰC NGHIỆM", "4.2 Các backbone khác (Table 1, 10)",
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
         ["Hiệu ứng = Fox − Sampling trên POPE-Adversarial."],
         size=16, color=INK, after=0)

# --------------------------------------------------------------------------- #
# 4.3  MME / MMBench / MathVista
# --------------------------------------------------------------------------- #
s = new_slide("4 · KẾT QUẢ THỰC NGHIỆM", "4.3 MME, MMBench và MathVista",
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
         [[("CircularEval, 1 seed: ", {"bold": True}), ("Fox − Sampling = +3,29 (Ours, 1 seed); đang chạy thêm 2 seed.", {})]],
         size=17, anchor=MSO_ANCHOR.MIDDLE, after=0)

# --------------------------------------------------------------------------- #
# 4.3b  MME figure
# --------------------------------------------------------------------------- #
s = new_slide("4 · KẾT QUẢ THỰC NGHIỆM", "4.3 MME (Figure 5)",
              "Figure 5 của paper cho điểm MME theo từng tập con trên LLaVA-1.5 và InstructBLIP: Fox được báo là cải thiện tổng điểm trên mọi backbone. Nhóm đo MME bằng một bộ chấm tự viết vì bản phát hành không kèm script MME. "
              "Kết quả của nhóm có chiều khác: tắt phần can thiệp thì điểm tăng 58,4 trên mười seed, nên phần can thiệp trừ điểm, còn lợi ích của Fox so với baseline đến từ lượt chạy kép.")
fig(s, 5, 0.89, 1.95, 7.6, 4.3, "điểm MME theo tập con trên LLaVA-1.5 và InstructBLIP")
caption(s, 0.89, 6.3, 7.6, "Hình 5 của paper: MME trên LLaVA-1.5 và InstructBLIP (Sampling, VCD, ICD, SID, Fox)")
add_card(s, 8.8, 1.95, 3.65, 4.4)
add_text(s, 9.05, 2.1, 3.2, 0.4, ["Ours"], size=20, bold=True, color=BLUE, after=0)
add_text(s, 9.05, 2.7, 3.2, 1.0, ["+58,4"], size=44, bold=True, color=BLUE, after=0)
add_text(s, 9.05, 3.85, 3.2, 2.4, ["fox off − Fox, 10 seed; khoảng 90%: +44,9 đến +71,9."], size=15, color=INK, after=0)

# --------------------------------------------------------------------------- #
# 5.1  ablation figures
# --------------------------------------------------------------------------- #
s = new_slide("5 · PHÂN TÍCH VÀ ABLATION", "5.1 Ablation: chọn head và cổng JSD", "")
fig(s, 8, 0.89, 1.95, 5.6, 3.0, "hiệu của head chẩn đoán trừ head ngẫu nhiên theo K")
caption(s, 0.89, 4.95, 5.6, "Hình 8 của paper: head chẩn đoán so với head ngẫu nhiên")
add_text(s, 0.89, 5.4, 5.6, 1.3, [[("Ours: ", {"bold": True}), ("head ngẫu nhiên kém 0,49 trên tổng +5,03 (POPE-Adversarial, LLaVA-1.5).", {})]], size=16, color=NAVY, after=0)
fig(s, 19, 6.95, 1.95, 5.5, 3.6, "ví dụ caption: giải mã không có cổng JSD mất thông tin ngữ cảnh, Fox đúng")
caption(s, 6.95, 5.55, 5.5, "Hình 19 của paper: vai trò của cổng JSD")
add_text(s, 6.95, 5.95, 5.5, 0.9, [[("Ours: ", {"bold": True}), ("trên POPE cổng gần như không hoạt động; thứ tự các chiến lược fusion ở Table 14 (CHAIR) bị đảo.", {})]], size=16, color=NAVY, after=0)

# --------------------------------------------------------------------------- #
# 5.2  sensitivity
# --------------------------------------------------------------------------- #
s = new_slide("5 · PHÂN TÍCH VÀ ABLATION", "5.2 Độ nhạy siêu tham số", "")
fig(s, 9, 0.89, 1.95, 11.56, 4.4, "CHAIR_S, CHAIR_I và F1 theo k, τ_JS và β trên LLaVA-1.5")
caption(s, 0.89, 6.4, 11.56, "Hình 9 của paper: độ nhạy theo k, τ_JS, β trên LLaVA-1.5 (đường nét đứt: Sampling); InstructBLIP và Shikra ở phụ lục", size=14)

# --------------------------------------------------------------------------- #
# 6  conclusion
# --------------------------------------------------------------------------- #
s = new_slide("6 · KẾT LUẬN", "6 Kết luận", "")
items = (("Chẩn đoán", "Đường tắt từ system prompt qua các head rủi ro; điểm S = m_sys · H_vis"),
         ("Can thiệp", "Bão hòa logit attention ở các head rủi ro: L̃ = Π_dtype(L − γ); không huấn luyện lại"),
         ("Hợp nhất", "Hai nhánh P_obs và P_do hòa giải bằng cổng JSD: z_final = z_obs + λ_t · z_do"),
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
# appendix figures
# --------------------------------------------------------------------------- #
REF_NEW = len(prs.slides) - N_ORIG
page_no[0] += 1                    # the closing slide takes this slot, so appendix page numbers match slide positions
APPX = ((6, "Đánh giá hỗ trợ bởi GPT-4V trên ba backbone", "điểm ACC và Detail của Baseline, VCD, SID, OPERA, Fox trên LLaVA, InstructBLIP, Shikra"),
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
                  f"Figure {n} của paper (Fox, ICML 2026): {title}. Hình bổ sung của paper.")
    fig(s, n, 0.89, 1.95, 11.56, 4.4, descr)
    caption(s, 0.89, 6.4, 11.56, f"Hình {n}: {title}", size=14)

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
