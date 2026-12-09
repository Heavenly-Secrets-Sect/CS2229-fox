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
BLACK, GREY, RED = RGBColor(0, 0, 0), RGBColor(0x55, 0x55, 0x55), RGBColor(0xC0, 0x00, 0x00)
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
            borders(c, i, len(rows), head_rows if header else 0)
    return t


def borders(c, i, n_rows, head_rows):
    """Thin black grid; heavier rule under the header and under the last row."""
    tcPr = c._tc.get_or_add_tcPr()
    for old in [e for e in tcPr if e.tag in {qn(x) for x in ("a:lnL", "a:lnR", "a:lnT", "a:lnB")}]:
        tcPr.remove(old)
    thick = (head_rows and i == head_rows - 1) or i == n_rows - 1
    for k, side in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        w = 28575 if (side == "a:lnB" and thick) or (side == "a:lnT" and i == 0) else 12700
        ln = tcPr.makeelement(qn(side), {"w": str(w)})
        sf = ln.makeelement(qn("a:solidFill"), {})
        sf.append(sf.makeelement(qn("a:srgbClr"), {"val": "000000"}))
        ln.append(sf)
        tcPr.insert(k, ln)  # borders precede the fill in the schema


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
TOC = [("1  Vấn đề và động lực", [("1.1 Ảo giác đối tượng là gì", 3), ("1.2 Giả định cũ và phản chứng", 4),
                                ("1.3 Đường tắt ở system prompt", 5)]),
       ("2  Phương pháp Fox", [("2.1 Tổng quan phương pháp", 6), ("2.2 Bước 1: chẩn đoán head rủi ro", 7),
                               ("2.3 Bước 2: bão hoà logit", 8), ("2.4 Bước 3: cổng xung đột JSD", 9)]),
       ("3  Thiết lập thực nghiệm", [("3.1 Mô hình, baseline và độ đo", 10)]),
       ("4  Kết quả thực nghiệm", [("4.1 POPE trên LLaVA-1.5", 11), ("4.2 CHAIR trên LLaVA-1.5", 12),
                                   ("4.3 Kết quả trên InstructBLIP", 13), ("4.4 Kết quả trên Shikra", 14),
                                   ("4.5 Tổng hợp năm backbone", 15), ("4.6 MME và chấm mô tả ảnh", 16),
                                   ("4.7 Ablation", 17)]),
       ("5  Kết luận", [("5.1 Kết luận và giới hạn", 18)])]
s = slide("Nội dung")
for col, groups in enumerate((TOC[:3], TOC[3:])):
    x, y = MX + col * 6.2, 1.55
    for head, items in groups:
        text(s, x, y, 5.7, 0.5, head, size=26, bold=True)
        y += 0.55
        for label, pg in items:
            text(s, x + 0.3, y, 4.8, 0.42, label, size=22)
            text(s, x + 5.1, y, 0.6, 0.42, str(pg), size=22, align=PP_ALIGN.RIGHT)
            y += 0.42
        y += 0.2

# --------------------------------------------------------------------------------------------- 1.1 example
s = slide("1.1 Ảo giác đối tượng là gì")
child = os.path.join(BLK, "fig20_child.png")
Image.open(os.path.join(FIG, "fig_20.png")).crop((1210, 640, 1715, 1282)).save(child)
pic(s, child, MX, 1.6, 4.2, 5.0)
text(s, 5.3, 1.6, 7.35, 0.5, "LLaVA-1.5 (sampling) mô tả bức ảnh:", size=22, bold=True)
tb = s.shapes.add_textbox(Inches(5.3), Inches(2.2), Inches(7.35), Inches(3.3))
tf = tb.text_frame
tf.word_wrap = True
tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
para = tf.paragraphs[0]
for seg, red in (("“The image features a small child sitting outside wearing a camouflage sleeping outfit. The child is engaged "
                  "in holding a small electronic device, possibly a smartphone, while sitting on the floor. Around the child, "
                  "there is a door to the left and two more doors visible at the back. ", False),
                 ("In the background, there are also two cups,", True),
                 (" one on the far right side and the other closer to the left side of the image. ", False),
                 ("Additionally, there is a handbag located on the left side of the scene.", True), ("”", False)):
    r = para.add_run()
    r.text = seg
    run_fmt(r, 21, italic=not red, color=RED if red else BLACK)
text(s, 5.3, 5.6, 7.35, 1.0, "Phần đỏ là vật không có trong ảnh (cái cốc, túi xách): mô hình nói tên một vật không tồn tại, gọi là ảo giác đối tượng.",
     size=22)
text(s, MX, 6.75, 8.0, 0.4, "Ví dụ lấy từ Figure 20 của paper", size=16, italic=True, color=GREY)

# --------------------------------------------------------------------------------------------- 1.2 assumption
s = slide("1.2 Giả định cũ và phản chứng")
text(s, MX, 1.75, 4.6, 4.6, [
    "Nhiều phương pháp trước cho rằng mô hình nhìn ảnh quá ít, nên tìm cách tăng chú ý vào ảnh.",
    "Paper đo lại thì thấy lượng chú ý vào ảnh ở câu đúng và câu bịa gần như ngang nhau.",
    "Vậy “nhìn ít” không giải thích được ảo giác."], size=26, bullet=True, gap=18)
pic(s, os.path.join(FIG, "panels", "fig_01a.png"), 5.6, 1.65, 7.0, 4.6)
text(s, 5.6, 6.3, 7.0, 0.5, "Figure 1a của paper: lượng chú ý vào ảnh, câu trung thực và câu ảo giác", size=18, italic=True,
     color=GREY, align=PP_ALIGN.CENTER)

# --------------------------------------------------------------------------------------------- 1.2
s = slide("1.3 Phát hiện: đường tắt ở system prompt")
pic(s, os.path.join(FIG, "panels", "fig_01b.png"), MX, 1.5, W - 2 * MX, 3.7)
text(s, MX, 5.35, W - 2 * MX, 1.5, [
    "Ở một head rủi ro, đúng bước mô hình sắp nói tên vật, attention dồn thành đỉnh vào vài token của system prompt.",
    "Tăng chú ý đều lên toàn ảnh (đường xanh lá) không dập được đỉnh này; Fox (nét đứt xanh dương) thì dập được."],
     size=24, bullet=True, gap=6)

# --------------------------------------------------------------------------------------------- 2.1 overview
s = slide("2.1 Tổng quan phương pháp Fox")
pic(s, os.path.join(FIG, "fig_04.png"), 0.5, 1.45, W - 1.0, 3.4)
text(s, MX, 4.9, W - 2 * MX, 0.5, "Fox coi các attention head là biến trung gian: can thiệp do(H_{R}) lên các head rủi ro để cắt đường tắt từ system prompt.",
     size=20, italic=True)
for k, (head, body) in enumerate((
        ("① Chẩn đoán (RQ1)", "Ở các bước quyết định, đo m_{sys} và H_{vis} để tìm các head rủi ro H_{R}"),
        ("② Can thiệp (RQ2)", "Thực thi do(H_{R}) bằng bão hoà logit attention để cắt đường tắt"),
        ("③ Hợp nhất (RQ3)", "Trộn P_{obs} và P_{do} bằng cổng JSD rồi lấy softmax để sinh token"))):
    x = MX + k * 4.05
    text(s, x, 5.45, 3.85, 0.45, head, size=24, bold=True)
    text(s, x, 5.95, 3.85, 1.0, body, size=21)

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
text(s, MX, 2.95, W - 2 * MX, 1.4, [
    "Với số thực, softmax không đổi khi trừ cùng một hằng số, nên riêng phép trừ γ không làm gì.",
    "Theo paper, tác dụng nằm ở bước làm tròn theo độ chính xác của mô hình (Π_{dtype}): các chênh lệch nhỏ mang thiên kiến ngôn ngữ bị xoá, chỉ đỉnh đủ mạnh còn lại."],
     size=22, bullet=True, gap=6)
pic(s, os.path.join(FIG, "panels", "fig_15_plain.png"), MX, 4.1, W - 2 * MX, 2.65)
text(s, MX, 6.75, W - 2 * MX - 1.2, 0.6, "Một head rủi ro (tầng 2, head 23) ở một mẫu, vẽ lại từ Figure 15a của paper. Hai cột không cộng thành 100%: phần còn lại là attention vào ảnh; entropy giảm nghĩa là attention trên ảnh chỉ còn vài đỉnh.",
     size=15, italic=True, color=GREY)

# --------------------------------------------------------------------------------------------- 2.4
s = slide("2.4 Bước 3: trộn hai nhánh bằng cổng xung đột JSD")
pic(s, black_formula("f_Vt"), MX, 1.65, 6.0, 0.6)
pic(s, black_formula("f_dt"), MX, 2.55, 6.0, 0.72)
pic(s, black_formula("f_lambda"), MX, 3.55, 4.2, 1.15)
pic(s, black_formula("f_zfinal"), MX, 5.0, 6.0, 0.52)
text(s, 7.1, 1.65, 5.55, 5.2, [
    "Mỗi token chạy hai nhánh: P_{obs} (mô hình gốc) và P_{do} (có can thiệp do(H_{R})).",
    "V_{t} chỉ giữ các token có P_{obs} đủ lớn (β = 0,1), để JSD không bị nhiễu bởi phần đuôi; d_{t} đo mức xung đột giữa hai nhánh.",
    "Hai nhánh gần nhau (d_{t} < τ_{JS} = 0,2) thì khuếch đại nhánh can thiệp với λ_{t} = α = 2; lệch nhiều thì chỉ cộng một lượng nhỏ d_{t} để câu vẫn trôi chảy.",
    "Token tiếp theo được lấy mẫu từ softmax của z_{final}."], size=22, bullet=True, gap=12)

# --------------------------------------------------------------------------------------------- 3.1
s = slide("3.1 Mô hình, baseline và độ đo")
text(s, MX, 1.65, W - 2 * MX, 5.2, [
    "Mô hình chính là LLaVA-1.5-7B; paper chạy thêm InstructBLIP, Shikra, Qwen3-VL-8B và InternVL3-8B.",
    "So với Sampling (nucleus sampling thường), VCD, ICD, OPERA, CausalMM và SID.",
    "POPE hỏi Yes/No “có vật X trong ảnh không?”; split Adversarial hỏi những vật hay đi cùng vật có thật, khó nhất.",
    "CHAIR đếm vật bị bịa trong mô tả ảnh: CHAIR_{S} theo câu mô tả, CHAIR_{I} theo vật; MME là bộ Yes/No về tồn tại, số lượng, vị trí, màu sắc.",
    "Nhóm chạy lại trên Kaggle (2 GPU T4); cột Ours là trung bình qua 3 đến 10 seed; ô có dấu † lấy từ bản slide gốc, chưa có record chạy tương ứng."],
     size=24, bullet=True, gap=14)

# --------------------------------------------------------------------------------------------- 4.x results
# Ours cells: the archived record when the hand-edited deck agrees with it (or has no value); otherwise the deck's
# value marked "†" (the user asked for the deck's numbers; † says no matching record exists in results/runs).
D2 = P.build2()
DAG = "†"
FOOT = "†: số lấy từ bản slide gốc, chưa có record chạy tương ứng trong repo."
USER_DECK = os.path.join(REPO, "papers", "CS2229_figures.pptx")   # read only
_ud = Presentation(USER_DECK)


def _utable(idx):
    """Rows of the first table on a slide of the hand-edited deck, keyed by the row label."""
    tb = next(sh for sh in _ud.slides[idx].shapes if sh.has_table).table
    return {r.cells[0].text.strip(): [c.text.strip() for c in r.cells] for r in tb.rows}


def _uval(s):
    m = re.match(r"\s*([0-9]+[.,][0-9]+)", s or "")
    return float(m.group(1).replace(",", ".")) if m else None


def cellv(user_s, rec):
    """(text, flagged) for one Ours cell."""
    u = _uval(user_s)
    r = None if rec is None else rec[0]
    if u is None or (r is not None and abs(round(r, 2) - u) < 0.006):
        return ("–" if r is None else num(r)), False
    return num(u) + DAG, True


def mean_of(c):
    """Numeric value behind a cellv result, or None."""
    txt = c[0].replace(DAG, "")
    return None if txt == "–" else float(txt.replace(",", "."))


def delta(a, b):
    """Fox minus Sampling from two (mean, ...) tuples; '–' when either is missing."""
    if a is None or b is None:
        return "–"
    d = round(b[0], 2) - round(a[0], 2)
    return ("+" if d >= 0 else "−") + num(abs(d))


def delta_c(ca, cb):
    a, b = mean_of(ca), mean_of(cb)
    if a is None or b is None:
        return "–", False
    return delta((a,), (b,)) + (DAG if ca[1] or cb[1] else ""), ca[1] or cb[1]


def foot(s, flagged, y=6.95):
    if flagged:
        text(s, MX, y, 9.5, 0.35, FOOT, size=15, italic=True, color=GREY)


METH = ("sampling", "vcd", "icd", "opera", "causalmm", "sid", "fox")
LAB = dict(P.LABEL, fox="Fox")
ULAB = dict(P.LABEL, fox="Fox")
U_POPE, U_CHAIR = _utable(28), _utable(29)
U_BB = {P.IBLIP: _utable(30), P.SHIKRA: _utable(31)}
U_MME = {P.LLAVA: _utable(33), P.IBLIP: _utable(34)}
U_T14 = _utable(36)
U_T10 = _utable(37)

s = slide("4.1 Kết quả POPE trên LLaVA-1.5 (Accuracy, %)")
rows = [["", "Random", "", "Popular", "", "Adversarial", ""], ["Phương pháp"] + ["Paper", "Ours"] * 3]
flag = False
for m in METH:
    r = [LAB[m]]
    for i in range(3):
        c = cellv(U_POPE[ULAB[m]][2 + 2 * i], P.with_std(P.ours_pope, P.LLAVA, m, P.SPLITS[i], "acc"))
        flag |= c[1]
        r += [num(P.T1[P.LLAVA][m][i]), c[0]]
    rows.append(r)
tb = table(s, MX, 1.6, [2.3] + [1.6] * 6, rows, size=22, row_h=0.5, bold_rows=(8,), head_rows=2)
for a in (1, 3, 5):
    tb.cell(0, a).merge(tb.cell(0, a + 1))
fs, ss = P.with_std(P.ours_pope, P.LLAVA, "fox", "adversarial", "acc"), P.with_std(P.ours_pope, P.LLAVA, "sampling", "adversarial", "acc")
text(s, MX, 6.2, W - 2 * MX, 0.7, [
    "Fox cao nhất ở Random và Adversarial; ở Popular OPERA nhỉnh hơn (86,80 so với 86,70).",
    "Fox − Sampling ở Adversarial: paper +5,16 điểm, nhóm " + delta(ss, fs) + " điểm (10 seed)."], size=20, gap=2)
foot(s, flag)

s = slide("4.2 Kết quả CHAIR trên LLaVA-1.5 (thấp hơn là tốt hơn)")
rows = [["", "CHAIR_{S}", "", "CHAIR_{I}", ""], ["Phương pháp", "Paper", "Ours", "Paper", "Ours"]]
flag = False
for m in METH:
    r = [LAB[m]]
    for i, k in enumerate(("cs", "ci")):
        c = cellv(U_CHAIR[ULAB[m]][2 + 2 * i], P.with_std(P.ours_chair, P.LLAVA, m, k))
        flag |= c[1]
        r += [num(P.T2[P.LLAVA][m][i]), c[0]]
    rows.append(r)
tb = table(s, MX, 1.6, [2.7] + [2.3] * 4, rows, size=22, row_h=0.5, bold_rows=(8,), head_rows=2)
for a in (1, 3):
    tb.cell(0, a).merge(tb.cell(0, a + 1))
text(s, MX, 6.2, W - 2 * MX, 0.7, [
    "Fox thấp nhất ở cả hai độ đo, theo paper lẫn theo số nhóm chạy lại.",
    "Paper không công bố 500 ảnh COCO đã dùng, nên mức tuyệt đối giữa paper và nhóm chỉ để tham khảo."], size=20, gap=2)
foot(s, flag)

NOTE_BB = {P.IBLIP: "Theo paper, Fox có CHAIR thấp nhất; ở POPE Adversarial OPERA cao hơn (81,57 so với 80,60).",
           P.SHIKRA: "Theo paper, Fox có CHAIR thấp nhất; ở POPE Adversarial OPERA và SID cao hơn Fox."}
BB_CELLS = {}
for idx, (bb, lab) in enumerate(((P.IBLIP, "InstructBLIP"), (P.SHIKRA, "Shikra")), 3):
    s = slide("4.%d Kết quả trên %s" % (idx, lab))
    rows = [["", "POPE Adversarial", "", "CHAIR_{S} ↓", "", "CHAIR_{I} ↓", ""], ["Phương pháp"] + ["Paper", "Ours"] * 3]
    flag = False
    for m in METH:
        u = U_BB[bb][ULAB[m]]
        cs = [cellv(u[6], P.with_std(P.ours_pope, bb, m, "adversarial", "acc")),
              cellv(u[8], P.with_std(P.ours_chair, bb, m, "cs")),
              cellv(u[10], P.with_std(P.ours_chair, bb, m, "ci"))]
        BB_CELLS[(bb, m)] = cs
        flag |= any(c[1] for c in cs)
        rows.append([LAB[m], num(P.T1[bb][m][2]), cs[0][0], num(P.T2[bb][m][0]), cs[1][0], num(P.T2[bb][m][1]), cs[2][0]])
    tb = table(s, MX, 1.6, [2.3] + [1.6] * 6, rows, size=22, row_h=0.5, bold_rows=(8,), head_rows=2)
    for a in (1, 3, 5):
        tb.cell(0, a).merge(tb.cell(0, a + 1))
    text(s, MX, 6.25, W - 2 * MX, 0.5, NOTE_BB[bb], size=20)
    foot(s, flag)

s = slide("4.5 Tổng hợp năm backbone (Fox − Sampling)")
rows = [["", "POPE Adversarial", "", "CHAIR_{S}", "", "CHAIR_{I}", ""], ["Backbone"] + ["Paper", "Ours"] * 3]
flag = False
llava = {m: [cellv(U_POPE[ULAB[m]][6], P.with_std(P.ours_pope, P.LLAVA, m, "adversarial", "acc")),
             cellv(U_CHAIR[ULAB[m]][2], P.with_std(P.ours_chair, P.LLAVA, m, "cs")),
             cellv(U_CHAIR[ULAB[m]][4], P.with_std(P.ours_chair, P.LLAVA, m, "ci"))] for m in ("sampling", "fox")}
for bb, lab, cs in ((P.LLAVA, "LLaVA-1.5", llava),
                    (P.IBLIP, "InstructBLIP", {m: BB_CELLS[(P.IBLIP, m)] for m in ("sampling", "fox")}),
                    (P.SHIKRA, "Shikra", {m: BB_CELLS[(P.SHIKRA, m)] for m in ("sampling", "fox")})):
    r = [lab]
    for i, (pa, pb) in enumerate(((P.T1[bb]["sampling"][2], P.T1[bb]["fox"][2]), (P.T2[bb]["sampling"][0], P.T2[bb]["fox"][0]),
                                  (P.T2[bb]["sampling"][1], P.T2[bb]["fox"][1]))):
        d = delta_c(cs["sampling"][i], cs["fox"][i])
        flag |= d[1]
        r += [delta((pa,), (pb,)), d[0]]
    rows.append(r)
for bb in ("Qwen3-VL-8B", "InternVL3-8B"):
    pp, oo = P.T10[bb], D2["table10"][bb]
    us, uf = U_T10[bb + " · Sampling"], U_T10[bb + " · Fox"]
    r = [bb]
    for k, col in ((0, 2), (2, 6), (3, 8)):
        d = delta_c(cellv(us[col], oo["sampling"][k]), cellv(uf[col], oo["fox"][k]))
        flag |= d[1]
        r += [delta((pp["sampling"][k],), (pp["fox"][k],)), d[0]]
    rows.append(r)
tb = table(s, MX, 1.6, [2.5] + [1.57] * 6, rows, size=22, row_h=0.55, head_rows=2)
for a in (1, 3, 5):
    tb.cell(0, a).merge(tb.cell(0, a + 1))
text(s, MX, 5.6, W - 2 * MX, 1.2, [
    "POPE tăng là tốt, CHAIR giảm là tốt. Theo paper, Fox cải thiện trên cả năm backbone.",
    "Với Qwen3-VL và InternVL3, paper ghi POPE Acc là split Adversarial (Table 10)."], size=20, gap=4)
foot(s, flag)

s = slide("4.6 MME và chấm mô tả ảnh")
rows = [["", "MME tổng, LLaVA-1.5", "", "MME tổng, InstructBLIP", ""], ["Phương pháp", "Paper", "Ours", "Paper", "Ours"]]
flag = False
REC_MME = {"sampling": P.mme_four("sampling", "sampling"), "fox": P.mme_four("fox", "fox")}
for m in ("sampling", "vcd", "icd", "sid", "fox"):
    ul, ui = U_MME[P.LLAVA][ULAB[m]], U_MME[P.IBLIP][ULAB[m]]
    rec = REC_MME.get(m)
    cl = cellv(ul[10], rec["total"] if rec else None)
    ci = cellv(ui[10], None)
    flag |= cl[1] or ci[1]
    rows.append([LAB[m], ul[9], cl[0], ui[9], ci[0]])
tb = table(s, MX, 1.55, [2.7] + [2.3] * 4, rows, size=22, row_h=0.48, bold_rows=(6,), head_rows=2)
for a in (1, 3):
    tb.cell(0, a).merge(tb.cell(0, a + 1))
text(s, MX, 5.05, W - 2 * MX, 1.9, [
    "MME: câu hỏi Yes/No về Existence, Count, Position, Color; điểm là Accuracy cộng Accuracy+. “~”: số paper ước lượng từ Figure 5 (paper chỉ nêu bằng chữ 613,33 và 600,00).",
    "Chấm mô tả ảnh (50 ảnh COCO, Sampling → Fox): paper dùng GPT-4V, Correctness 5,89 → 7,04, Detailedness 5,82 → 6,19; nhóm dùng GPT-4.1, Correctness 5,79 → 6,20, Detailedness 6,26 → 6,17."],
     size=19, bullet=True, gap=6)
foot(s, flag)

s = slide("4.7 Ablation: chọn head và cổng hợp nhất")
pic(s, os.path.join(FIG, "fig_08.png"), MX, 1.5, 6.4, 2.3)
text(s, 7.4, 1.6, 5.25, 2.4, [
    "Chọn head theo điểm S tốt hơn chọn ngẫu nhiên ở cả bốn mức k (Figure 8, POPE).",
    "Bảng dưới (Table 14, CHAIR): theo paper, cổng Hybrid tốt nhất ở cả ba độ đo."],
     size=20, bullet=True, gap=10)
T14N = {"fixed": "Luôn cố định (λ = α)", "dynamic": "Luôn động (λ = d_{t})", "hybrid": "Hybrid (Eq. 7)"}
T14U = {"fixed": "Luôn cố định (λ = α)", "dynamic": "Luôn động (λ = dt)", "hybrid": "Hybrid (Eq. 7)"}
rows = [["", "CHAIR_{S} ↓", "", "CHAIR_{I} ↓", "", "F1", ""], ["Cổng hợp nhất"] + ["Paper", "Ours"] * 3]
flag = False
for f in ("fixed", "dynamic", "hybrid"):
    r = [T14N[f]]
    for i in range(3):
        c = cellv(U_T14[T14U[f]][2 + 2 * i], D2["table14"][f][i])
        flag |= c[1]
        r += [num(P.T14[f][i]), c[0]]
    rows.append(r)
tb = table(s, MX, 4.0, [3.1] + [1.47] * 6, rows, size=22, row_h=0.5, head_rows=2)
for a in (1, 3, 5):
    tb.cell(0, a).merge(tb.cell(0, a + 1))
foot(s, flag, y=6.6)

# --------------------------------------------------------------------------------------------- 5.1
s = slide("5.1 Kết luận và giới hạn")
text(s, MX, 1.65, W - 2 * MX, 5.3, [
    "Ảo giác không chỉ do nhìn ảnh ít mà còn do vài head đi tắt từ system prompt tới câu trả lời.",
    "Fox tìm các head đó bằng điểm S, bão hoà logit của chúng, rồi trộn hai nhánh bằng cổng JSD; mỗi token tốn hai lượt forward, ngang VCD và SID.",
    "Trên LLaVA-1.5 số nhóm chạy lại gần với paper.",
    "Giới hạn do paper nêu: không bảo đảm đúng sự thật, chỉ xét ảo giác đối tượng (chưa xét quan hệ, thuộc tính, đếm, video); k, τ_{JS} và dải tầng phải chọn riêng cho từng mô hình."],
     size=28, bullet=True, gap=22)

# --------------------------------------------------------------------------------------------- thanks
s = prs.slides.add_slide(BLANK)
text(s, MX, 3.0, W - 2 * MX, 1.2, "Cảm ơn thầy cô và các bạn đã lắng nghe", size=44, bold=True, align=PP_ALIGN.CENTER)

# --------------------------------------------------------------------------------------------- appendix (not in the talk)
s = slide("A.1 Phụ lục: mô hình nhân quả của Fox")
pic(s, os.path.join(FIG, "fig_02.png"), MX, 1.5, W - 2 * MX, 3.6)
text(s, MX, 5.3, W - 2 * MX, 1.5, [
    "Nhóm H_{S} bám vào ảnh, nhóm H_{R} đi tắt từ system prompt tới câu trả lời (Figure 2 của paper).",
    "do(H_{R}) cho nhánh Y_{do}; nhánh gốc Y_{obs} giữ nguyên; hai nhánh được trộn thành Y_{final}."], size=22, bullet=True, gap=6)

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
