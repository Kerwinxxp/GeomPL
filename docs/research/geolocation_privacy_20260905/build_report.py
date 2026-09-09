"""Render the canonical research Markdown and preserve clickable primary citations."""
import html
import json
import re
from pathlib import Path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
OUTPUT = ROOT / 'output/pdf/geolocation_image_privacy_research_20260905.pdf'
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont('CJK', 'C:/Windows/Fonts/msyh.ttc', subfontIndex=0))
pdfmetrics.registerFont(TTFont('CJKB', 'C:/Windows/Fonts/msyhbd.ttc', subfontIndex=0))
STYLE = {
    'h1': ParagraphStyle('h1', fontName='CJKB', fontSize=20, leading=29, spaceAfter=16, textColor=colors.HexColor('#14394e'), wordWrap='CJK'),
    'h2': ParagraphStyle('h2', fontName='CJKB', fontSize=12.2, leading=18, spaceBefore=11, spaceAfter=7, textColor=colors.HexColor('#176078'), wordWrap='CJK', keepWithNext=True),
    'p': ParagraphStyle('p', fontName='CJK', fontSize=10, leading=16.7, spaceAfter=8.2, textColor=colors.HexColor('#283440'), wordWrap='CJK', alignment=TA_LEFT),
    'cell': ParagraphStyle('cell', fontName='CJK', fontSize=9.1, leading=14, wordWrap='CJK'),
}

def inline(value):
    chunks = []
    end = 0
    for m in re.finditer(r'\[([^\]]+)\]\((https?://[^)]+)\)', value):
        chunks.append(html.escape(value[end:m.start()]))
        chunks.append(f'<link href="{html.escape(m[2], quote=True)}" color="#126b94"><u>{html.escape(m[1])}</u></link>')
        end = m.end()
    chunks.append(html.escape(value[end:]))
    return ''.join(chunks)

source = (BASE/'report-source.md').read_text(encoding='utf-8')
story = []
for page_index, page in enumerate(source.split('---PAGE---')):
    if page_index:
        story.append(PageBreak())
    blocks = page.strip().split('\n\n')
    for block in blocks:
        if block.startswith('# '):
            story.append(Paragraph(inline(block[2:]), STYLE['h1']))
        elif block.startswith('## '):
            story.append(Paragraph(inline(block[3:]), STYLE['h2']))
        elif block.startswith('|'):
            rows = []
            for line in block.splitlines():
                if re.match(r'^\|\s*-', line):
                    continue
                rows.append([Paragraph(inline(c.strip()),STYLE['cell']) for c in line.strip('|').split('|')])
            table = Table(rows, colWidths=[188, 108, 207], hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e3eef3')),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white, colors.HexColor('#f6f8fa')]),
                ('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
                ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
            ]))
            story.extend([table,Spacer(1,12)])
        else:
            story.append(Paragraph(inline(block.replace('\n',' ')), STYLE['p']))

def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor('#cfdee6'))
    canvas.line(46, 38, 549, 38)
    canvas.setFont('CJK',8)
    canvas.setFillColor(colors.HexColor('#5b6d7a'))
    canvas.drawString(46,25,'GeoBayes  /  研究调研  /  2026-09-05')
    canvas.drawRightString(549,25,str(doc.page))

doc = SimpleDocTemplate(str(OUTPUT),pagesize=(595.28,841.89),rightMargin=46,leftMargin=46,topMargin=40,bottomMargin=53,
    title='图像地理定位隐私：近三年顶会研究与 GeoBayes 的选择',author='GeoBayes research review')
doc.build(story,onFirstPage=footer,onLaterPages=footer)

ledger=[]
for p in source.split('\n\n'):
    links = re.findall(r'\[([^\]]+)\]\((https?://[^)]+)\)',p)
    if links:
        ledger.append({'claim_and_source_context':p,'sources':[{'title':t,'url':u,'access_date':'2026-09-05'} for t,u in links]})
(BASE/'claim-to-source-ledger.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2),encoding='utf-8')
print(OUTPUT)
