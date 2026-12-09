#!/usr/bin/env python3
"""Short CS2229 deck (14 slides): white background, black Times New Roman, large text, paper figures.

Written for the advisor's remark that the long deck looked AI-generated and overloaded. Output goes to
papers/CS2229_simple.pptx; the hand-edited decks in papers/ are never touched.

    PYTHONPATH=src python3 slides/build_simple_deck.py
"""
import os
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import paper_tables as P  # noqa: E402

FIG = os.path.join(REPO, "papers", "figures")
FML = os.path.join(REPO, "papers", "formulas")
BLK = os.path.join(REPO, "papers", "formulas_black")
OUT = os.path.join(REPO, "papers", "CS2229_simple.pptx")
LOGO = os.path.join(REPO, "papers", "uit_logo.png")
FONT = "Times New Roman"
BLACK, GREY = RGBColor(0, 0, 0), RGBColor(0x55, 0x55, 0x55)
W, H = 13.333, 7.5
MX = 0.7  # side margin


def black_formula(name):
    """Formulas are rendered navy for the old template; recolour to pure black, keep the alpha."""
    os.makedirs(BLK, exist_ok=True)
    dst = os.path.join(BLK, name + ".png")
    if not os.path.exists(dst):
        im = Image.open(os.path.join(FML, name + ".png")).convert("RGBA")
        im.putdata([(0, 0, 0, a) for (_, _, _, a) in im.getdata()])
        im.save(dst)
    return dst


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


def run_fmt(r, size, bold=False, italic=False, color=BLACK):
    r.font.name, r.font.size, r.font.bold, r.font.italic = FONT, Pt(size), bold, italic
    r.font.color.rgb = color
    rpr = r._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", FONT)


def text(s, x, y, w, h, paras, size=28, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullet=False,
         color=BLACK, gap=10, italic=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, t in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(gap)
        r = p.add_run()
        r.text = ("•  " + t) if bullet else t
        run_fmt(r, size, bold, italic, color)
    return tb


def slide(title):
    s = prs.slides.add_slide(BLANK)
    text(s, MX, 0.45, W - 2 * MX, 0.9, title, size=38, bold=True)
    ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(MX), Inches(1.3), Inches(W - MX), Inches(1.3))
    ln.line.color.rgb, ln.line.width = BLACK, Pt(1.5)
    text(s, W - MX - 1.0, H - 0.55, 1.0, 0.35, str(len(prs.slides)), size=16, color=GREY, align=PP_ALIGN.RIGHT)
    return s


def pic(s, path, x, y, w=None, h=None):
    """Place an image keeping its aspect ratio inside the (w, h) box, centred in it."""
    iw, ih = Image.open(path).size
    k = min((w or 99) / iw, (h or 99) / ih)
    pw, ph = iw * k, ih * k
    ox = x + ((w - pw) / 2 if w else 0)
    oy = y + ((h - ph) / 2 if h else 0)
    return s.shapes.add_picture(path, Inches(ox), Inches(oy), Inches(pw), Inches(ph))


def source(s, label):
    text(s, MX, H - 0.55, W - 2 * MX, 0.35, label, size=16, color=GREY, italic=True)


def box(s, x, y, w, h, label, size=24, bold=False, shape=MSO_SHAPE.RECTANGLE):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid()
    b.fill.fore_color.rgb = RGBColor(255, 255, 255)
    b.line.color.rgb, b.line.width = BLACK, Pt(1.75)
    b.shadow.inherit = False
    tf = b.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    for i, t in enumerate([label] if isinstance(label, str) else label):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = t
        run_fmt(r, size, bold)
    return b


def arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb, c.line.width = BLACK, Pt(2.25)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def table(s, x, y, col_w, rows, size=22, row_h=0.62, bold_rows=(), header=True, head_rows=1):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(col_w)),
                           Inches(row_h * len(rows))).table
    tblPr = t._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No Style, No Grid"
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.fill.background()
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.08)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(v)
            run_fmt(r, size, bold=(header and i < head_rows) or i in bold_rows)
            tcPr = c._tc.get_or_add_tcPr()
            thick = (header and i == head_rows - 1) or i == len(rows) - 1
            for k, side in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
                w = 28575 if (side == "a:lnB" and thick) or (side == "a:lnT" and i == 0) else 12700
                ln = tcPr.makeelement(qn(side), {"w": str(w)})
                sf = ln.makeelement(qn("a:solidFill"), {})
                sf.append(sf.makeelement(qn("a:srgbClr"), {"val": "000000"}))
                ln.append(sf)
                tcPr.insert(k, ln)  # borders precede the fill in the schema
    return t


def cropped(name, l, t, r, b):
    """Trim a panel that still shows a sliver of its neighbour."""
    os.makedirs(BLK, exist_ok=True)
    dst = os.path.join(BLK, name + "_crop.png")
    im = Image.open(os.path.join(FIG, "panels", name + ".png"))
    im.crop((int(im.width * l), int(im.height * t), int(im.width * r), int(im.height * b))).save(dst)
    return dst


def num(v, d=2):
    return ("%." + str(d) + "f") % v


def ours(o, d=2):
    return "–" if o is None else num(o[0], d)


# --------------------------------------------------------------------------------------------- 1. cover
s = prs.slides.add_slide(BLANK)
text(s, MX, 0.4, W - 2 * MX, 1.2, ["ĐẠI HỌC QUỐC GIA THÀNH PHỐ HỒ CHÍ MINH", "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN",
                                   "KHOA KHOA HỌC MÁY TÍNH"], size=22, bold=True, align=PP_ALIGN.CENTER, gap=2)
if os.path.exists(LOGO):
    pic(s, LOGO, W / 2 - 0.8, 1.75, 1.6, 1.3)
text(s, MX, 3.15, W - 2 * MX, 0.5, "ĐỒ ÁN MÔN HỌC  ·  CS2229 – THUẬT TOÁN VÀ LÝ THUYẾT MÁY HỌC", size=22, align=PP_ALIGN.CENTER)
text(s, MX, 3.75, W - 2 * MX, 0.7, "FOX: DISMANTLING PATHOLOGICAL SHORTCUTS", size=32, bold=True, align=PP_ALIGN.CENTER)
text(s, MX, 4.4, W - 2 * MX, 0.6, "Giảm ảo giác cho LVLM  ·  ICML 2026", size=28, bold=True, align=PP_ALIGN.CENTER)
text(s, 2.6, 5.35, 8.4, 1.3, ["Giảng viên hướng dẫn:  TS. Lương Ngọc Hoàng",
                             "Học viên thực hiện:  Nguyễn Tuấn Kiệt  ·  MSHV 26848106",
                             "                                    Phan Hoàng Tuấn  ·  MSHV 26848249"], size=22, gap=4)
text(s, MX, 6.8, W - 2 * MX, 0.4, "TP. Hồ Chí Minh, tháng 12/2026", size=20, align=PP_ALIGN.CENTER)

# --------------------------------------------------------------------------------------------- 2. contents
TOC = [("1  Vấn đề và động lực", [("1.1 Ảo giác đối tượng và giả định cũ", 3), ("1.2 Đường tắt ở system prompt", 4)]),
       ("2  Phương pháp Fox", [("2.1 Ý tưởng tổng quan của Fox", 5), ("2.2 Bước 1: chẩn đoán head rủi ro", 6),
                               ("2.3 Bước 2: bão hoà logit", 7), ("2.4 Bước 3: cổng JSD", 8)]),
       ("3  Thiết lập thực nghiệm", [("3.1 Mô hình, baseline và độ đo", 9)]),
       ("4  Kết quả thực nghiệm", [("4.1 Kết quả POPE", 10), ("4.2 Kết quả CHAIR", 11), ("4.3 MME và mô tả ảnh", 12),
                                   ("4.4 Ablation", 13)]),
       ("5  Kết luận", [("5.1 Kết luận và giới hạn", 14)])]
s = slide("Nội dung")
for col, groups in enumerate((TOC[:2], TOC[2:])):
    x, y = MX + col * 6.3, 1.65
    for head, items in groups:
        text(s, x, y, 5.9, 0.5, head, size=28, bold=True)
        y += 0.6
        for label, pg in items:
            text(s, x + 0.3, y, 5.0, 0.45, label, size=24)
            text(s, x + 5.3, y, 0.6, 0.45, str(pg), size=24, align=PP_ALIGN.RIGHT)
            y += 0.5
        y += 0.25

# --------------------------------------------------------------------------------------------- 2. problem
s = slide("1.1 Ảo giác đối tượng và giả định cũ")
text(s, MX, 1.7, 6.0, 4.8, [
    "LVLM mô tả cả những vật không có trong ảnh.",
    "Cách làm phổ biến: tăng sự chú ý vào token ảnh, giả định ảo giác xảy ra khi mô hình “nhìn ít”.",
    "Paper kiểm tra giả định này."], size=28, bullet=True, gap=18)
pic(s, os.path.join(FIG, "panels", "fig_01a.png"), 7.0, 1.8, 5.65, 3.6)
text(s, 7.0, 5.5, 5.65, 1.0, "Cường độ chú ý vào ảnh gần như giống nhau giữa câu trung thực và câu ảo giác.",
     size=22, italic=True)
source(s, "Hình: paper, Figure 1a")

# --------------------------------------------------------------------------------------------- 3. shortcut
s = slide("1.2 Phát hiện: đường tắt ở system prompt")
pic(s, os.path.join(FIG, "panels", "fig_01b.png"), MX, 1.5, W - 2 * MX, 3.5)
text(s, MX, 5.2, W - 2 * MX, 1.6, [
    "Phần lớn attention dồn vào vài token của system prompt (đỉnh đỏ), không phải token ảnh.",
    "Mô hình dựa vào ngôn ngữ có sẵn thay vì bằng chứng thị giác: đường tắt bệnh lý."],
     size=24, bullet=True, gap=4)
source(s, "Hình: paper, Figure 1b")

# --------------------------------------------------------------------------------------------- 4. overview
s = slide("2.1 Ý tưởng tổng quan của Fox")
pic(s, os.path.join(FIG, "fig_04.png"), 0.5, 1.5, W - 1.0, 3.3)
text(s, MX, 4.95, W - 2 * MX, 1.8, [
    "Chẩn đoán: chọn các head đang dựa vào system prompt.",
    "Can thiệp: bão hoà logit attention của các head đó.",
    "Phối hợp: trộn hai nhánh (có / không can thiệp) bằng cổng JSD."],
     size=24, bullet=True, gap=4)
source(s, "Hình: paper, Figure 4")

# --------------------------------------------------------------------------------------------- 5. diagnosis
s = slide("2.2 Bước 1: chẩn đoán head rủi ro")
text(s, MX, 1.65, 6.2, 1.0, "Head nào dựa vào system prompt mà ít nhìn ảnh thì rủi ro cao.", size=26)
pic(s, black_formula("f_S"), MX, 2.75, 6.2, 0.9)
text(s, MX, 3.9, 6.2, 2.6, [
    "m_sys: lượng attention dồn vào system prompt.",
    "H_vis: độ bất định (entropy) của attention trên token ảnh.",
    "Giữ top-k head có điểm S cao nhất."], size=26, bullet=True, gap=12)
pic(s, cropped("fig_03a", 0.0, 0.0, 0.955, 0.93), 7.2, 1.7, 5.45, 4.3)
text(s, 7.2, 6.05, 5.45, 0.8, "Đường ROC: điểm S tách được câu ảo giác khỏi câu trung thực.", size=22, italic=True)
source(s, "Hình: paper, Figure 3")

# --------------------------------------------------------------------------------------------- 6. intervention
s = slide("2.3 Bước 2: can thiệp bằng bão hoà logit")
pic(s, black_formula("f_Atilde"), MX, 1.7, 7.4, 1.0)
text(s, MX, 2.95, W - 2 * MX, 1.0, "Trừ hằng số γ rồi ép về độ chính xác thấp (fp16): các logit lớn bị gom về cùng mức.", size=26)
y0 = 4.45
box(s, 0.7, y0, 2.5, 1.3, ["Logit gốc L", "(head rủi ro)"], 24)
box(s, 3.9, y0, 2.5, 1.3, ["Trừ γ", "L − γ"], 24)
box(s, 7.1, y0, 2.5, 1.3, ["Ép kiểu", "Π_dtype"], 24)
box(s, 10.3, y0, 2.3, 1.3, ["Softmax"], 24)
for a, b in ((3.2, 3.9), (6.4, 7.1), (9.6, 10.3)):
    arrow(s, a, y0 + 0.65, b, y0 + 0.65)
text(s, MX, 6.1, W - 2 * MX, 0.9, "Kết quả: đỉnh attention ở system prompt bị dập, trọng số trải ra các token ảnh.",
     size=24, italic=True)

# --------------------------------------------------------------------------------------------- 7. gate
s = slide("2.4 Bước 3: phối hợp hai nhánh bằng cổng JSD")
text(s, MX, 1.6, W - 2 * MX, 0.9, "Hai phân phối: P_obs (giữ nguyên) và P_do (đã can thiệp). Đo mức xung đột:", size=26)
pic(s, black_formula("f_dt"), MX, 2.4, 7.2, 1.0)
text(s, 8.3, 2.7, 4.4, 0.9, "d_t: JSD cắt ngắn", size=24)
box(s, 0.7, 3.75, 3.0, 0.95, ["d_t < τ_JS"], 26)
box(s, 0.7, 4.95, 3.0, 0.95, ["d_t ≥ τ_JS"], 26)
box(s, 4.7, 3.75, 4.6, 0.95, ["Ít xung đột: λ_t = α"], 26)
box(s, 4.7, 4.95, 4.6, 0.95, ["Nhiều xung đột: λ_t = d_t"], 26)
arrow(s, 3.7, 4.225, 4.7, 4.225)
arrow(s, 3.7, 5.425, 4.7, 5.425)
text(s, MX, 6.2, 2.6, 0.5, "Kết hợp cuối:", size=24)
pic(s, black_formula("f_zfinal"), 3.2, 6.15, 6.0, 0.6)
source(s, "Eq. 6–7 của paper; α = 2, τ_JS = 0,2 theo paper")

# --------------------------------------------------------------------------------------------- 8. setup
s = slide("3.1 Mô hình, baseline và độ đo")
text(s, MX, 1.65, W - 2 * MX, 5.0, [
    "Mô hình: LLaVA-1.5-7B (chính); InstructBLIP và Shikra (phụ lục).",
    "Baseline: Sampling, VCD, ICD, SID (và OPERA, CausalMM).",
    "POPE: câu hỏi Yes/No “có vật X không?”, ba split Random, Popular, Adversarial; đo Accuracy.",
    "CHAIR: tỉ lệ vật bị bịa trong mô tả ảnh, CHAIR_S (câu) và CHAIR_I (vật); càng thấp càng tốt.",
    "MME: Yes/No theo chiều Existence, Count, Position, Color; GPT-4V chấm mô tả ảnh.",
    "Nhóm chạy lại trên Kaggle (2×T4): trung bình qua nhiều seed."], size=28, bullet=True, gap=16)

# --------------------------------------------------------------------------------------------- 9. POPE
s = slide("4.1 Kết quả POPE (LLaVA-1.5), Accuracy %")
METH = ("sampling", "vcd", "icd", "sid", "fox")
rows = [["", "Random", "", "Popular", "", "Adversarial", ""], [""] + ["Paper", "Ours"] * 3]
for m in METH:
    r = [P.LABEL[m]]
    for i in range(3):
        r += [num(P.T1[P.LLAVA][m][i]), ours(P.with_std(P.ours_pope, P.LLAVA, m, P.SPLITS[i], "acc"))]
    rows.append(r)
tb = table(s, MX, 1.7, [1.9] + [1.65] * 6, rows, size=22, row_h=0.62, bold_rows=(6,), head_rows=2)
for a in (1, 3, 5):
    tb.cell(0, a).merge(tb.cell(0, a + 1))
text(s, MX, 6.2, W - 2 * MX, 0.8, [
    "Fox cao nhất ở split khó nhất (Adversarial): paper 81,93; nhóm chạy lại 81,76.",
    "Fox − Sampling: paper +5,16, nhóm +5,03."], size=22, gap=2)
source(s, "Ours: trung bình qua 3 seed (Adversarial: 10 seed)")

# --------------------------------------------------------------------------------------------- 10. CHAIR
s = slide("4.2 Kết quả CHAIR (LLaVA-1.5), thấp là tốt")
rows = [["", "CHAIR_S paper", "CHAIR_S ours", "CHAIR_I paper", "CHAIR_I ours"]]
for m in METH:
    rows.append([P.LABEL[m]] + [v for i, k in enumerate(("cs", "ci"))
                                for v in (num(P.T2[P.LLAVA][m][i]), ours(P.with_std(P.ours_chair, P.LLAVA, m, k)))])
table(s, MX, 1.75, [2.2, 2.6, 2.5, 2.6, 2.5], rows, size=24, row_h=0.68, bold_rows=(5,))
text(s, MX, 6.0, W - 2 * MX, 1.0, [
    "Fox thấp nhất ở cả hai độ đo: paper 46,40 / 12,90; nhóm chạy lại 46,82 / 13,66."], size=24)
source(s, "Mức tuyệt đối của CHAIR phụ thuộc tập 500 ảnh COCO; paper không nêu tập này")

# --------------------------------------------------------------------------------------------- 11. MME + GPT-4V
s = slide("4.3 MME và đánh giá mô tả ảnh")
pic(s, os.path.join(FIG, "fig_05.png"), MX, 1.6, 6.3, 4.6)
text(s, 7.3, 1.7, 5.4, 4.6, [
    "MME: Fox nâng tổng điểm LLaVA-1.5 lên 613,33 (SID: 600,00).",
    "Nhóm chạy lại: 557,83 → 610,17 (Sampling → Fox, 10 seed).",
    "GPT-4V chấm mô tả: độ đúng tăng mà độ chi tiết không giảm."], size=26, bullet=True, gap=16)
source(s, "Hình: paper, Figure 5. Nhóm dùng GPT-4.1 thay GPT-4V cho phần chấm mô tả")

# --------------------------------------------------------------------------------------------- 12. ablation
s = slide("4.4 Ablation: chọn head có chủ đích")
pic(s, os.path.join(FIG, "fig_08.png"), MX, 1.7, 7.0, 3.6)
text(s, 8.0, 1.8, 4.7, 4.3, [
    "Chọn head theo điểm S tốt hơn chọn ngẫu nhiên ở mọi k.",
    "Bỏ cổng JSD thì kết quả kém đi: cổng cần thiết."], size=26, bullet=True, gap=16)
source(s, "Hình: paper, Figure 8 (Δ so với chọn ngẫu nhiên)")

# --------------------------------------------------------------------------------------------- 13. conclusion
s = slide("5.1 Kết luận và giới hạn")
text(s, MX, 1.65, W - 2 * MX, 5.0, [
    "Ảo giác đến từ đường tắt ở system prompt, không phải thiếu chú ý vào ảnh.",
    "Fox: chẩn đoán head rủi ro, bão hoà logit, trộn hai nhánh bằng cổng JSD.",
    "Cải thiện POPE, CHAIR, MME mà không giảm độ chi tiết; nhóm tái lập được xu hướng.",
    "Giới hạn: mã phát hành khác paper ở vài siêu tham số; tốn thêm một nhánh giải mã; một số số liệu CHAIR không so được tuyệt đối."],
     size=30, bullet=True, gap=16)

# --------------------------------------------------------------------------------------------- 14. thanks
s = prs.slides.add_slide(BLANK)
text(s, MX, 3.0, W - 2 * MX, 1.2, "Cảm ơn thầy cô và các bạn đã lắng nghe", size=44, bold=True, align=PP_ALIGN.CENTER)

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
