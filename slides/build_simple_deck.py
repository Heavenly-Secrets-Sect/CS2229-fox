#!/usr/bin/env python3
"""Short CS2229 deck (14 slides): white background, black Times New Roman, large text, paper figures.

Written for the advisor's remark that the long deck looked AI-generated and overloaded. Output goes to
papers/CS2229_simple.pptx; the hand-edited decks in papers/ are never touched.

    PYTHONPATH=src python3 slides/build_simple_deck.py
"""
import os
import re
import sys
from io import BytesIO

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
#: The user's hand-edited long deck. Only READ here: its results slides (every paper table with the paper's and our
#: numbers side by side) are carried over cell by cell and restyled; the file itself is never written.
USER_DECK = os.path.join(REPO, "papers", "CS2229_figures.pptx")
USER_RESULTS = range(28, 38)  # its slides 29-38, "6.1" ... "6.9"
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


def marked(paragraph):
    """A source paragraph back to plain text with _{..} / ^{..} for its sub- and superscript runs."""
    out = []
    for r in paragraph.runs:
        b = r._r.get_or_add_rPr().get("baseline")
        if b and int(b) < 0:
            out.append("_{%s}" % r.text)
        elif b and int(b) > 0:
            out.append("^{%s}" % r.text)
        else:
            out.append(r.text)
    return "".join(out)


def _pt(run, default):
    return run.font.size.pt / SCALE if run is not None and run.font.size else default


def port_table(s, src):
    """Rebuild a table of the user's deck with its exact cell text, spans and geometry, in this deck's style."""
    st = src.table
    nr, nc = len(st.rows), len(st.columns)
    head = 0
    for i in range(nr):
        fill = st.cell(i, 0)._tc.tcPr
        if fill is not None and b"14224A" in fill.xml.encode():
            head = i + 1
        else:
            break
    t = s.shapes.add_table(nr, nc, src.left, src.top, src.width, src.height).table
    tblPr = t._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    for j in range(nc):
        t.columns[j].width = st.columns[j].width
    for i in range(nr):
        t.rows[i].height = st.rows[i].height
    for i in range(nr):
        for j in range(nc):
            sc, c = st.cell(i, j), t.cell(i, j)
            c.fill.background()
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.06)
            borders(c, i, nr, head)
            if sc.is_spanned:
                continue
            sp = sc.text_frame.paragraphs[0]
            run = sp.runs[0] if sp.runs else None
            p = c.text_frame.paragraphs[0]
            p.alignment = sp.alignment if sp.alignment is not None else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
            add_runs(p, marked(sp), _pt(run, 14), bold=i < head or bool(run is not None and run.font.bold))
    for i in range(nr):
        for j in range(nc):
            sc = st.cell(i, j)
            if sc.is_merge_origin:
                t.cell(i, j).merge(t.cell(i + sc.span_height - 1, j + sc.span_width - 1))
    return t


def port_slide(src, title):
    """One results slide of the user's deck: same tables, figures and notes, restyled (white, black, Times)."""
    s = slide(title)
    for sh in src.shapes:
        top = sh.top / 914400
        if top < 1.8 or top > 6.9:      # the old template's band, eyebrow, title and footer
            continue
        if sh.has_table:
            port_table(s, sh)
        elif sh.shape_type == 13:
            pic_ = s.shapes.add_picture(BytesIO(sh.image.blob), sh.left, sh.top, sh.width, sh.height)
            pic_.crop_left, pic_.crop_right, pic_.crop_top, pic_.crop_bottom = (
                sh.crop_left, sh.crop_right, sh.crop_top, sh.crop_bottom)
        elif sh.has_text_frame and sh.text_frame.text.strip():
            tb = s.shapes.add_textbox(sh.left, sh.top, sh.width, sh.height)
            tf = tb.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            first = True
            for sp in sh.text_frame.paragraphs:
                if not sp.text.strip():
                    continue
                p = tf.paragraphs[0] if first else tf.add_paragraph()
                first = False
                bullet = sp._p.pPr is not None and sp._p.pPr.find(qn("a:buChar")) is not None
                run = sp.runs[0] if sp.runs else None
                p.space_after = Pt(4)
                add_runs(p, ("•  " if bullet else "") + marked(sp), _pt(run, 15),
                         italic=bool(run is not None and run.font.italic))
    return s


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
       ("2  Phương pháp Fox", [("2.1 Góc nhìn nhân quả", 5), ("2.2 Tổng quan phương pháp", 6),
                               ("2.3 Bước 1: chẩn đoán head rủi ro", 7), ("2.4 Bước 2: bão hoà logit", 8),
                               ("2.5 Bước 3: cổng xung đột JSD", 9)]),
       ("3  Thiết lập thực nghiệm", [("3.1 Mô hình, baseline và độ đo", 10)]),
       ("4  Kết quả thực nghiệm", [("4.1 POPE trên LLaVA-1.5", 11), ("4.2 CHAIR trên LLaVA-1.5", 12),
                                   ("4.3 Kết quả trên InstructBLIP", 13), ("4.4 Kết quả trên Shikra", 14),
                                   ("4.5 MME: đo cái gì và kết quả", 15), ("4.6 MME: số liệu", 16),
                                   ("4.7 MME trên InstructBLIP", 17), ("4.8 Chấm mô tả ảnh bằng GPT-4V", 18),
                                   ("4.9 Ablation: head và cổng hợp nhất", 19), ("4.10 Tổng quát hoá", 20)]),
       ("5  Kết luận", [("5.1 Kết luận và giới hạn", 21)])]
s = slide("Nội dung")
for col, groups in enumerate((TOC[:3], TOC[3:])):
    x, y = MX + col * 6.2, 1.55
    for head, items in groups:
        text(s, x, y, 5.7, 0.5, head, size=26, bold=True)
        y += 0.52
        for label, pg in items:
            text(s, x + 0.3, y, 4.8, 0.4, label, size=21)
            text(s, x + 5.1, y, 0.6, 0.4, str(pg), size=21, align=PP_ALIGN.RIGHT)
            y += 0.38
        y += 0.2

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

# --------------------------------------------------------------------------------------------- 2.2 overview
s = slide("2.2 Tổng quan phương pháp Fox")
pic(s, os.path.join(FIG, "fig_04.png"), 0.5, 1.5, W - 1.0, 3.45)
for k, (head, body) in enumerate((
        ("① Chẩn đoán (RQ1)", "Ở các bước quyết định, đo m_{sys} và H_{vis} để tìm các head rủi ro H_{R}"),
        ("② Can thiệp (RQ2)", "Thực thi do(H_{R}) bằng bão hoà logit attention để cắt đường tắt"),
        ("③ Hợp nhất (RQ3)", "Trộn P_{obs} và P_{do} bằng cổng JSD rồi lấy softmax để sinh token"))):
    x = MX + k * 4.05
    text(s, x, 5.2, 3.85, 0.45, head, size=24, bold=True)
    text(s, x, 5.7, 3.85, 1.2, body, size=21)
text(s, MX, 6.95, 8.0, 0.35, "Figure 4 của paper", size=16, italic=True, color=GREY)

# --------------------------------------------------------------------------------------------- 2.3
s = slide("2.3 Bước 1: chẩn đoán head rủi ro")
pic(s, black_formula("f_S"), MX, 1.65, 6.3, 0.85)
text(s, MX, 2.8, 6.3, 3.9, [
    "m_{sys}: phần attention dồn vào system prompt; H_{vis}: entropy của attention trên token ảnh, tức mức độ tản mát.",
    "Head vừa dồn vào system prompt vừa nhìn ảnh tản mát thì S cao; không cần nhãn, tính lại ở mỗi bước sinh.",
    "Mỗi tầng từ 2 đến 13, 45% số head có S cao nhất được đưa vào H_{R} để can thiệp."], size=22, bullet=True, gap=14)
pic(s, cropped("fig_03a", 0.0, 0.0, 0.955, 0.93), 7.3, 1.6, 5.35, 4.5)
text(s, 7.3, 6.15, 5.35, 0.6, "Figure 3a: ROC của điểm S, AUC = 0,818", size=18, italic=True,
     color=GREY, align=PP_ALIGN.CENTER)

# --------------------------------------------------------------------------------------------- 2.3
s = slide("2.4 Bước 2: can thiệp bằng bão hoà logit")
pic(s, black_formula("f_inter"), MX, 1.5, 8.0, 1.25)
text(s, MX, 2.95, W - 2 * MX, 1.4, [
    "Với số thực, softmax không đổi khi trừ cùng một hằng số, nên riêng phép trừ γ không làm gì.",
    "Theo paper, tác dụng nằm ở bước làm tròn theo độ chính xác của mô hình (Π_{dtype}): các chênh lệch nhỏ mang thiên kiến ngôn ngữ bị xoá, chỉ đỉnh đủ mạnh còn lại."],
     size=22, bullet=True, gap=6)
pic(s, os.path.join(FIG, "panels", "fig_15_plain.png"), MX, 4.1, W - 2 * MX, 2.65)
text(s, MX, 6.75, W - 2 * MX - 1.2, 0.6, "Một head rủi ro (tầng 2, head 23) ở một mẫu, vẽ lại từ Figure 15a của paper. Hai cột không cộng thành 100%: phần còn lại là attention vào ảnh; entropy giảm nghĩa là attention trên ảnh chỉ còn vài đỉnh.",
     size=15, italic=True, color=GREY)

# --------------------------------------------------------------------------------------------- 2.5
s = slide("2.5 Bước 3: trộn hai nhánh bằng cổng xung đột JSD")
pic(s, black_formula("f_Vt"), MX, 1.55, 8.4, 0.8)
pic(s, black_formula("f_dt"), MX, 2.55, 8.4, 1.0)
pic(s, black_formula("f_lambda"), MX, 3.75, 5.6, 1.5)
pic(s, black_formula("f_zfinal"), MX, 5.45, 8.4, 0.72)
text(s, 9.6, 1.65, 3.05, 4.5, ["P_{obs}: nhánh gốc", "P_{do}: nhánh có do(H_{R})", "α = 2, β = 0,1, τ_{JS} = 0,2"],
     size=22, gap=14)

# --------------------------------------------------------------------------------------------- 3.1
s = slide("3.1 Mô hình, baseline và độ đo")
text(s, MX, 1.65, W - 2 * MX, 5.2, [
    "Mô hình chính là LLaVA-1.5-7B; paper chạy thêm InstructBLIP, Shikra, Qwen3-VL-8B và InternVL3-8B.",
    "So với Sampling (nucleus sampling thường), VCD, ICD, OPERA, CausalMM và SID.",
    "POPE hỏi Yes/No “có vật X trong ảnh không?” trên ba split Random, Popular, Adversarial; Adversarial hỏi những vật hay đi cùng vật có thật.",
    "CHAIR đếm vật bị bịa trong mô tả ảnh: CHAIR_{S} theo câu mô tả, CHAIR_{I} theo vật; MME là bộ Yes/No về tồn tại, số lượng, vị trí, màu sắc.",
    "Nhóm chạy lại các bảng trên Kaggle (2 GPU T4); cột Ours là trung bình ± độ lệch chuẩn qua 3 đến 10 seed."],
     size=24, bullet=True, gap=14)

# --------------------------------------------------------------------------------------------- 4.x results
src_deck = Presentation(USER_DECK)
for k, idx in enumerate(USER_RESULTS, 1):
    src = src_deck.slides[idx]
    old = next(sh for sh in src.shapes if sh.is_placeholder).text_frame.text.strip()
    port_slide(src, "4.%d %s" % (k, re.sub(r"^\d+(\.\d+)?\s+", "", old)))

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
