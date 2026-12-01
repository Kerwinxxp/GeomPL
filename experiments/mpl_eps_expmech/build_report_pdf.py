"""Markdown -> PDF for the experiment reports (reportlab; no TeX / pandoc needed).

Supports: # / ## / ### headings, paragraphs, **bold**, `code`, bullet lists, numbered lists,
pipe tables, images (![caption](relative/path.png)), horizontal rules, fenced code blocks.
Chinese text uses Microsoft YaHei (system TTC); Latin text the same font (it covers Latin).
Run: python experiments/mpl_eps_expmech/build_report_pdf.py REPORT_zh.md [REPORT_en.md ...]
"""
import re
import sys
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle, Preformatted)

HERE = Path(sys.argv[1]).resolve().parent if len(sys.argv) > 1 else Path(__file__).resolve().parent
FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Body", str(FONTS / "msyh.ttc"), subfontIndex=0))
pdfmetrics.registerFont(TTFont("Bold", str(FONTS / "msyhbd.ttc"), subfontIndex=0))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "consola.ttf")) if (FONTS / "consola.ttf").exists()
                        else TTFont("Mono", str(FONTS / "msyh.ttc"), subfontIndex=0))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Body", normal="Body", bold="Bold", italic="Body", boldItalic="Bold")

W, H = A4
MARGIN = 18 * mm
TEXT_W = W - 2 * MARGIN
S = {
    "h1": ParagraphStyle("h1", fontName="Bold", fontSize=17, leading=22, spaceAfter=8, spaceBefore=4),
    "h2": ParagraphStyle("h2", fontName="Bold", fontSize=13, leading=17, spaceBefore=12, spaceAfter=5),
    "h3": ParagraphStyle("h3", fontName="Bold", fontSize=11, leading=14.5, spaceBefore=8, spaceAfter=3),
    "p": ParagraphStyle("p", fontName="Body", fontSize=9.6, leading=14.5, spaceAfter=5, alignment=TA_LEFT, wordWrap="CJK"),
    "li": ParagraphStyle("li", fontName="Body", fontSize=9.6, leading=14, spaceAfter=1.5, wordWrap="CJK"),
    "cap": ParagraphStyle("cap", fontName="Body", fontSize=8.4, leading=11.5, textColor=colors.HexColor("#444444"),
                          spaceAfter=8, wordWrap="CJK"),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8.2, leading=10.5, wordWrap="CJK"),
    "cellh": ParagraphStyle("cellh", fontName="Bold", fontSize=8.2, leading=10.5),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8, leading=10.5, backColor=colors.HexColor("#f4f4f2"),
                           leftIndent=4, spaceAfter=6),
}


def inline(text):
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font name="Mono">\1</font>', text)
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1", text)
    return text


def image_flowable(path, caption, max_h=110 * mm):
    p = HERE / path
    w, h = PILImage.open(p).size
    scale = min(TEXT_W / w, max_h / h)
    img = Image(str(p), width=w * scale, height=h * scale)
    return KeepTogether([img, Spacer(1, 2), Paragraph(inline(caption), S["cap"])])


def table_flowable(rows):
    ncol = max(len(r) for r in rows)
    small = ncol >= 7                                     # wide tables: smaller type so headers do not break mid-word
    st_h = ParagraphStyle("cellh_s", parent=S["cellh"], fontSize=7.2, leading=9.2) if small else S["cellh"]
    st_c = ParagraphStyle("cell_s", parent=S["cell"], fontSize=7.4, leading=9.4) if small else S["cell"]
    data = [[Paragraph(inline(c), st_h if i == 0 else st_c) for c in r] + [""] * (ncol - len(r))
            for i, r in enumerate(rows)]
    from reportlab.pdfbase.pdfmetrics import stringWidth
    fs = st_c.fontSize
    pad = 13                                             # reportlab default cell padding, both sides

    def plain(txt):
        return re.sub(r"\*\*|`", "", txt)

    def need(txt):
        return min(stringWidth(plain(txt), "Body", fs), 60 * mm) + pad

    def floor(txt):
        return max((stringWidth(w, "Bold", fs) for w in plain(txt).split()), default=0) + pad

    needs = [max(need(r[j]) if j < len(r) else 0 for r in rows) for j in range(ncol)]
    floors = [max(floor(r[j]) if j < len(r) else 0 for r in rows) for j in range(ncol)]
    cw = [TEXT_W * (n / sum(needs)) for n in needs]
    for _ in range(4):                                  # enforce floors, shrink the others proportionally
        low = [j for j in range(ncol) if cw[j] < floors[j]]
        for j in low:
            cw[j] = floors[j]
        free = [j for j in range(ncol) if j not in low]
        excess = sum(cw) - TEXT_W
        if excess <= 0 or not free:
            break
        tot_free = sum(cw[j] for j in free)
        for j in free:
            cw[j] -= excess * cw[j] / tot_free
    t = Table(data, colWidths=cw, repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.black),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f6f4")]),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return [t, Spacer(1, 6)]


def build(md_path):
    lines = Path(md_path).read_text(encoding="utf-8").splitlines()
    story, i, para, bullets, numbered, table, code = [], 0, [], [], [], [], None

    def flush_para():
        if para:
            story.append(Paragraph(inline(" ".join(para)), S["p"]))
            para.clear()

    def flush_lists():
        for items, kind in ((bullets, "bullet"), (numbered, "1")):
            if items:
                story.append(ListFlowable([ListItem(Paragraph(inline(x), S["li"]), leftIndent=10) for x in items],
                                          bulletType=kind, start=None if kind == "bullet" else 1, leftIndent=12,
                                          bulletFontName="Body", bulletFontSize=8,
                                          **({} if kind == "bullet" else {"bulletFormat": "%s."})))
                story.append(Spacer(1, 4))
                items.clear()

    def flush_table():
        if table:
            story.extend(table_flowable([r for r in table if not re.match(r"^\s*\|?\s*-{2,}", r[0] if r else "")]))
            table.clear()

    while i < len(lines):
        ln = lines[i]
        if code is not None:
            if ln.startswith("```"):
                story.append(Preformatted("\n".join(code), S["code"]))
                code = None
            else:
                code.append(ln)
            i += 1
            continue
        if ln.startswith("```"):
            flush_para(); flush_lists(); flush_table(); code = []
        elif ln.startswith("|"):
            flush_para(); flush_lists()
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if not all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                table.append(cells)
        elif ln.startswith("#"):
            flush_para(); flush_lists(); flush_table()
            level = len(ln) - len(ln.lstrip("#"))
            story.append(Paragraph(inline(ln.lstrip("#").strip()), S[f"h{min(level, 3)}"]))
        elif ln.startswith("!["):
            flush_para(); flush_lists(); flush_table()
            m = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            story.append(image_flowable(m.group(2), m.group(1)))
        elif re.match(r"^\s*[-*] ", ln):
            flush_para(); flush_table()
            bullets.append(re.sub(r"^\s*[-*] ", "", ln))
        elif re.match(r"^\s*\d+\. ", ln):
            flush_para(); flush_table()
            numbered.append(re.sub(r"^\s*\d+\. ", "", ln))
        elif ln.strip() in ("---", "***"):
            flush_para(); flush_lists(); flush_table()
            story.append(PageBreak())
        elif ln.strip() == "":
            flush_para(); flush_lists(); flush_table()
        else:
            flush_lists(); flush_table()
            para.append(ln.strip())
        i += 1
    flush_para(); flush_lists(); flush_table()
    out = Path(md_path).with_suffix(".pdf")
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=16 * mm,
                            bottomMargin=16 * mm, title=Path(md_path).stem)

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Body", 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawRightString(W - MARGIN, 9 * mm, str(d.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(out)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        build(p)
