#!/usr/bin/env python3
"""Short CS2229 deck (14 slides): white background, black Times New Roman, large text, paper figures.

Written for the advisor's remark that the long deck looked AI-generated and overloaded. Output goes to
papers/CS2229_simple.pptx; the hand-edited decks in papers/ are never touched.

    PYTHONPATH=src python3 slides/build_simple_deck.py
"""
import os
import re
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


#: Every size below is written at the first draft's scale; the advisor found that too large, so all text is shrunk
#: by one factor rather than slide by slide (keeps the hierarchy between title, body and caption).
SCALE = 0.85


def run_fmt(r, size, bold=False, italic=False, color=BLACK):
    r.font.name, r.font.size, r.font.bold, r.font.italic = FONT, Pt(round(size * SCALE)), bold, italic
    r.font.color.rgb = color
    rpr = r._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", FONT)


#: ``_{...}`` and ``^{...}`` in any string become a real subscript / superscript run, so symbols read like the
#: rendered formulas (m_{sys}, τ_{JS}) instead of code (m_sys, tau_JS).
_MARK = re.compile(r"([_^])\{([^}]*)\}")


def add_runs(p, t, size, bold=False, italic=False, color=BLACK):
    pos = 0
    for m in list(_MARK.finditer(t)) + [None]:
        end = m.start() if m else len(t)
        if end > pos:
            r = p.add_run()
            r.text = t[pos:end]
            run_fmt(r, size, bold, italic, color)
        if m:
            r = p.add_run()
            r.text = m.group(2)
            run_fmt(r, size, bold, italic, color)
            r._r.get_or_add_rPr().set("baseline", "-25000" if m.group(1) == "_" else "30000")
            pos = m.end()


def text(s, x, y, w, h, paras, size=28, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullet=False,
         color=BLACK, gap=10, italic=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, t in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(gap)
        add_runs(p, ("•  " + t) if bullet else t, size, bold, italic, color)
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
        add_runs(p, t, size, bold)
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
            add_runs(p, str(v), size, bold=(header and i < head_rows) or i in bold_rows)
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
    """Vietnamese decimal comma, the same in tables and in running text."""
    return (("%." + str(d) + "f") % v).replace(".", ",")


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
       ("2  Phương pháp Fox", [("2.1 Góc nhìn nhân quả", 5), ("2.2 Bước 1: chẩn đoán head rủi ro", 6),
                               ("2.3 Bước 2: bão hoà logit", 7), ("2.4 Bước 3: cổng xung đột JSD", 8)]),
       ("3  Thiết lập thực nghiệm", [("3.1 Mô hình, baseline và độ đo", 9)]),
       ("4  Kết quả thực nghiệm", [("4.1 Kết quả POPE", 10), ("4.2 Kết quả CHAIR", 11), ("4.3 MME và chấm mô tả ảnh", 12),
                                   ("4.4 Ablation", 13)]),
       ("5  Kết luận", [("5.1 Kết luận và giới hạn", 14)])]
s = slide("Nội dung")
for col, groups in enumerate((TOC[:2], TOC[2:])):
    x, y = MX + col * 6.2, 1.65
    for head, items in groups:
        text(s, x, y, 5.7, 0.5, head, size=28, bold=True)
        y += 0.6
        for label, pg in items:
            text(s, x + 0.3, y, 4.8, 0.45, label, size=24)
            text(s, x + 5.1, y, 0.6, 0.45, str(pg), size=24, align=PP_ALIGN.RIGHT)
            y += 0.5
        y += 0.25

# --------------------------------------------------------------------------------------------- 1.1
s = slide("1.1 Ảo giác đối tượng và giả định cũ")
text(s, MX, 1.75, 4.6, 4.6, [
    "Mô hình thị giác – ngôn ngữ (LVLM) hay kể ra những vật không hề có trong ảnh.",
    "Nhiều phương pháp trước cho rằng mô hình nhìn ảnh quá ít, nên tìm cách tăng chú ý vào ảnh.",
    "Paper đo lại thì thấy lượng chú ý vào ảnh ở câu đúng và câu bịa gần như ngang nhau."], size=26, bullet=True, gap=18)
pic(s, os.path.join(FIG, "panels", "fig_01a.png"), 5.6, 1.65, 7.0, 4.6)
text(s, 5.6, 6.3, 7.0, 0.5, "Figure 1a của paper: lượng chú ý vào ảnh, câu trung thực và câu ảo giác", size=18, italic=True,
     color=GREY, align=PP_ALIGN.CENTER)

# --------------------------------------------------------------------------------------------- 1.2
s = slide("1.2 Phát hiện: đường tắt ở system prompt")
pic(s, os.path.join(FIG, "panels", "fig_01b.png"), MX, 1.5, W - 2 * MX, 3.7)
text(s, MX, 5.35, W - 2 * MX, 1.5, [
    "Ở một head rủi ro, đúng bước mô hình sắp nói tên vật, attention dồn thành đỉnh vào vài token của system prompt.",
    "Tăng chú ý đều lên toàn ảnh (đường xanh lá) không dập được đỉnh này; Fox (nét đứt xanh dương) thì dập được."],
     size=24, bullet=True, gap=6)

# --------------------------------------------------------------------------------------------- 2.1
s = slide("2.1 Góc nhìn nhân quả của Fox")
pic(s, os.path.join(FIG, "fig_02.png"), MX, 1.5, W - 2 * MX, 3.6)
text(s, MX, 5.25, W - 2 * MX, 1.7, [
    "Paper coi các attention head là biến trung gian: nhóm H_{S} bám vào ảnh, nhóm H_{R} đi tắt từ system prompt tới câu trả lời.",
    "Can thiệp do(H_{R}) cắt đường tắt và cho nhánh Y_{do}; nhánh gốc Y_{obs} vẫn giữ, hai nhánh được trộn thành Y_{final}.",
    "Ba bước tiếp theo trả lời ba câu hỏi: tìm H_{R} ở đâu, can thiệp thế nào, trộn ra sao."], size=22, bullet=True, gap=6)

# --------------------------------------------------------------------------------------------- 2.2
s = slide("2.2 Bước 1: chẩn đoán head rủi ro")
pic(s, black_formula("f_S"), MX, 1.65, 6.3, 0.85)
text(s, MX, 2.8, 6.3, 3.9, [
    "m_{sys}: phần attention dồn vào system prompt; H_{vis}: entropy của attention trên token ảnh, tức mức độ tản mát.",
    "Head vừa dồn vào system prompt vừa nhìn ảnh tản mát thì S cao; không cần nhãn, tính lại ở mỗi bước sinh.",
    "Mỗi tầng từ 2 đến 13, 45% số head có S cao nhất được đưa vào H_{R} để can thiệp."], size=22, bullet=True, gap=14)
pic(s, cropped("fig_03a", 0.0, 0.0, 0.955, 0.93), 7.3, 1.6, 5.35, 4.5)
text(s, 7.3, 6.15, 5.35, 0.6, "Figure 3a: ROC của điểm S, AUC = 0,818", size=18, italic=True,
     color=GREY, align=PP_ALIGN.CENTER)

# --------------------------------------------------------------------------------------------- 2.3
s = slide("2.3 Bước 2: can thiệp bằng bão hoà logit")
pic(s, black_formula("f_inter"), MX, 1.5, 8.0, 1.25)
text(s, MX, 2.95, W - 2 * MX, 1.6, [
    "Với số thực, softmax không đổi khi trừ cùng một hằng số, nên riêng phép trừ γ không làm gì.",
    "Tác dụng nằm ở bước làm tròn theo độ chính xác của mô hình (Π_{dtype}): chênh lệch nhỏ mang thiên kiến ngôn ngữ bị xoá, chỉ đỉnh đủ mạnh còn lại."],
     size=22, bullet=True, gap=6)
pic(s, os.path.join(FIG, "panels", "fig_15a.png"), 1.4, 4.45, W - 2.8, 2.35)
text(s, MX, 6.8, W - 2 * MX, 0.4, "Figure 15a, một head rủi ro: phần dồn vào system prompt giảm từ 84,05% còn 7,39%, attention trên ảnh tập trung hơn (H từ 4,36 còn 2,76)",
     size=16, italic=True, color=GREY, align=PP_ALIGN.CENTER)

# --------------------------------------------------------------------------------------------- 2.4
s = slide("2.4 Bước 3: trộn hai nhánh bằng cổng xung đột JSD")
F = 20
box(s, 0.9, 1.55, 4.0, 0.7, "P_{obs}: lượt 1, mô hình gốc", F)
box(s, 8.4, 1.55, 4.0, 0.7, "P_{do}: lượt 2, có do(H_{R})", F)
box(s, 4.4, 2.6, 4.5, 0.7, "d_{t} = JSD(P_{obs}, P_{do}) trên V_{t}", F)
arrow(s, 2.9, 2.25, 4.4, 2.95)
arrow(s, 10.4, 2.25, 8.9, 2.95)
box(s, 5.15, 3.55, 3.0, 1.1, "d_{t} < τ_{JS} ?", F, shape=MSO_SHAPE.DIAMOND)
arrow(s, 6.65, 3.3, 6.65, 3.55)
box(s, 1.2, 3.75, 3.0, 0.7, "λ_{t} = α", F)
box(s, 9.1, 3.75, 3.0, 0.7, "λ_{t} = d_{t}", F)
arrow(s, 5.15, 4.1, 4.2, 4.1)
arrow(s, 8.15, 4.1, 9.1, 4.1)
text(s, 4.2, 3.68, 0.95, 0.35, "có", size=18, align=PP_ALIGN.CENTER)
text(s, 8.15, 3.68, 0.95, 0.35, "không", size=18, align=PP_ALIGN.CENTER)
box(s, 4.4, 5.0, 4.5, 0.7, "z_{final} = z_{obs} + λ_{t} · z_{do}", F)
arrow(s, 2.7, 4.45, 4.4, 5.35)
arrow(s, 10.6, 4.45, 8.9, 5.35)
text(s, MX, 5.95, W - 2 * MX, 1.0, [
    "Hai nhánh gần nhau thì tin nhánh can thiệp và khuếch đại nó (α = 2); lệch nhiều thì chỉ cộng một lượng nhỏ d_{t} để câu vẫn trôi chảy.",
    "V_{t} chỉ gồm các token có P_{obs} > 0,1 · max P_{obs}, nên JSD không bị nhiễu bởi phần đuôi; τ_{JS} = 0,2."],
     size=20, bullet=True, gap=4)

# --------------------------------------------------------------------------------------------- 3.1
s = slide("3.1 Mô hình, baseline và độ đo")
text(s, MX, 1.65, W - 2 * MX, 5.2, [
    "Mô hình chính là LLaVA-1.5-7B; paper chạy thêm InstructBLIP, Shikra, Qwen3-VL-8B và InternVL3-8B.",
    "So với Sampling (nucleus sampling thường), VCD, ICD, OPERA, CausalMM và SID.",
    "POPE hỏi Yes/No “có vật X trong ảnh không?” trên ba split Random, Popular, Adversarial; Adversarial hỏi những vật hay đi cùng vật có thật.",
    "CHAIR đếm vật bị bịa trong mô tả ảnh: CHAIR_{S} theo câu mô tả, CHAIR_{I} theo vật; MME là bộ Yes/No về tồn tại, số lượng, vị trí, màu sắc.",
    "Nhóm chạy lại phần LLaVA-1.5 trên Kaggle (2 GPU T4), mỗi ô 3 seed, riêng POPE Adversarial, CHAIR và MME 10 seed."],
     size=24, bullet=True, gap=14)

# --------------------------------------------------------------------------------------------- 4.1 POPE
METH = ("sampling", "vcd", "icd", "opera", "causalmm", "sid", "fox")
LAB = dict(P.LABEL, fox="Fox")
s = slide("4.1 Kết quả POPE trên LLaVA-1.5 (Accuracy, %)")
rows = [["", "Random", "", "Popular", "", "Adversarial", ""], ["Phương pháp"] + ["Paper", "Ours"] * 3]
for m in METH:
    r = [LAB[m]]
    for i in range(3):
        r += [num(P.T1[P.LLAVA][m][i]), ours(P.with_std(P.ours_pope, P.LLAVA, m, P.SPLITS[i], "acc"))]
    rows.append(r)
tb = table(s, MX, 1.6, [2.0] + [1.65] * 6, rows, size=20, row_h=0.5, bold_rows=(8,), head_rows=2)
for a in (1, 3, 5):
    tb.cell(0, a).merge(tb.cell(0, a + 1))
text(s, MX, 6.25, W - 2 * MX, 0.9, [
    "Fox cao nhất ở Random và Adversarial; ở Popular OPERA nhỉnh hơn (86,80 so với 86,70).",
    "Ở Adversarial Fox hơn Sampling 5,16 điểm theo paper, 5,04 điểm theo số nhóm chạy lại."], size=20, gap=2)

# --------------------------------------------------------------------------------------------- 4.2 CHAIR
s = slide("4.2 Kết quả CHAIR trên LLaVA-1.5 (thấp hơn là tốt hơn)")
rows = [["", "CHAIR_{S}", "", "CHAIR_{I}", ""], ["Phương pháp", "Paper", "Ours", "Paper", "Ours"]]
for m in METH:
    rows.append([LAB[m]] + [v for i, k in enumerate(("cs", "ci"))
                            for v in (num(P.T2[P.LLAVA][m][i]), ours(P.with_std(P.ours_chair, P.LLAVA, m, k)))])
tb = table(s, MX, 1.6, [2.4, 2.35, 2.35, 2.35, 2.35], rows, size=20, row_h=0.5, bold_rows=(8,), head_rows=2)
for a in (1, 3):
    tb.cell(0, a).merge(tb.cell(0, a + 1))
text(s, MX, 6.25, W - 2 * MX, 0.9, [
    "Fox thấp nhất ở cả hai độ đo: paper 46,40 và 12,90, nhóm chạy lại 46,82 và 13,66.",
    "Paper không công bố 500 ảnh COCO đã dùng, nên mức tuyệt đối giữa paper và nhóm chỉ để tham khảo."], size=20, gap=2)

# --------------------------------------------------------------------------------------------- 4.3 MME + GPT-4V
s = slide("4.3 MME và chấm mô tả ảnh")
sm, fx = P.mme_four("sampling", "sampling"), P.mme_four("fox", "fox")
rows = [["Độ đo (Sampling → Fox)", "Paper", "Ours"],
        ["MME, tổng 4 tập con", "→ 613,33 (SID 600,00)", num(sm["total"][0]) + " → " + num(fx["total"][0])],
        ["Chấm mô tả: Correctness", "5,89 → 7,04", "5,79 → 6,20"],
        ["Chấm mô tả: Detailedness", "5,82 → 6,19", "6,26 → 6,17"]]
table(s, MX, 1.7, [4.4, 3.75, 3.75], rows, size=22, row_h=0.65)
text(s, MX, 4.6, W - 2 * MX, 2.3, [
    "MME gồm câu hỏi Yes/No về Existence, Count, Position, Color; điểm là Accuracy cộng Accuracy+. Paper không nêu bằng chữ tổng điểm của Sampling.",
    "Chấm mô tả: 50 ảnh COCO, paper dùng GPT-4V làm giám khảo; cả độ đúng lẫn độ chi tiết đều tăng (Figure 6).",
    "Nhóm dùng GPT-4.1 thay GPT-4V: độ đúng tăng 0,41 điểm nhưng khoảng tin cậy 90% còn chứa 0; độ chi tiết gần như giữ nguyên."], size=22, bullet=True, gap=10)

# --------------------------------------------------------------------------------------------- 4.4 ablation
s = slide("4.4 Ablation: chọn head và cổng hợp nhất")
pic(s, os.path.join(FIG, "fig_08.png"), MX, 1.8, 7.6, 3.4)
text(s, MX, 5.3, 7.6, 0.5, "Figure 8: mức tăng so với chọn head ngẫu nhiên, theo tỉ lệ k", size=18, italic=True, color=GREY,
     align=PP_ALIGN.CENTER)
text(s, 8.6, 1.8, 4.05, 4.6, [
    "Ở cả bốn mức k đã thử, chọn head theo điểm S đều tốt hơn chọn ngẫu nhiên.",
    "Bỏ cổng và luôn lấy λ = α thì CHAIR_{S} tăng từ 46,40 lên 49,20 (Table 14); luôn lấy λ = d_{t} cho 47,68."],
     size=24, bullet=True, gap=20)

# --------------------------------------------------------------------------------------------- 5.1
s = slide("5.1 Kết luận và giới hạn")
text(s, MX, 1.65, W - 2 * MX, 5.3, [
    "Ảo giác không chỉ do nhìn ảnh ít mà còn do vài head đi tắt từ system prompt tới câu trả lời.",
    "Fox tìm các head đó bằng điểm S, bão hoà logit của chúng, rồi trộn hai nhánh bằng cổng JSD; mỗi token tốn hai lượt forward, ngang VCD và SID.",
    "Fox tốt nhất ở hầu hết các ô POPE, CHAIR, MME; số nhóm chạy lại trên LLaVA-1.5 gần với paper.",
    "Giới hạn do paper nêu: không bảo đảm đúng sự thật, chỉ xét ảo giác đối tượng (chưa xét quan hệ, thuộc tính, đếm, video); k, τ_{JS} và dải tầng phải chọn riêng cho từng mô hình."],
     size=28, bullet=True, gap=22)

# --------------------------------------------------------------------------------------------- 14. thanks
s = prs.slides.add_slide(BLANK)
text(s, MX, 3.0, W - 2 * MX, 1.2, "Cảm ơn thầy cô và các bạn đã lắng nghe", size=44, bold=True, align=PP_ALIGN.CENTER)

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
