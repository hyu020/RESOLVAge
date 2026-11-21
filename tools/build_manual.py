"""Build the user guide and function reference manual from markdown/Quarto sources.

PDF output requires reportlab. HTML output also requires pandoc on PATH.
Run from any working directory with ``python tools/build_manual.py``.
"""
from html import escape
from pathlib import Path
import os
import re
import shutil
import subprocess
import textwrap

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageBreak, PageTemplate,
    Paragraph, Preformatted, Spacer, Table, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RELEASE_DATE = "21 November 2026"
AUTHOR_NAME = "Huichuan Yu"
AUTHOR_CONTACT = "Huichuan Yu <yuhch5@mail.sysu.edu.cn>"


def vignette_source():
    text = (ROOT / "vignettes/RESOLVAge.qmd").read_text(encoding="utf-8")
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    text = re.sub(r"```\{(python|bash)\}", r"```\1", text)
    text = re.sub(r"^#\|.*\n", "", text, flags=re.M)
    text = text.split("\n## References\n")[0]
    return "# User guide\n" + text


def inline(text):
    placeholders = []

    def _stash(match):
        placeholders.append(f'<font name="Mono">{escape(match.group(1))}</font>')
        return f"\x00CODE{len(placeholders) - 1}\x00"

    raw = re.sub(r"`([^`]+)`", _stash, text)
    escaped = escape(raw)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", escaped)
    escaped = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r'<link href="\2" color="#1a81c2">\1</link>', escaped)
    for idx, val in enumerate(placeholders):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", val)
    return escaped


def fonts():
    windir = Path(os.environ.get("WINDIR", "/nonexistent")) / "Fonts"
    options = [
        (windir / "arial.ttf", windir / "arialbd.ttf", windir / "ariali.ttf", windir / "consola.ttf"),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")),
    ]
    for regular, bold, italic, mono in options:
        if all(p.is_file() for p in (regular, bold, mono)):
            reg_list = [("Body", regular), ("BodyBold", bold), ("Mono", mono)]
            italic_name = "BodyItalic" if italic.is_file() else "Body"
            if italic.is_file():
                reg_list.append(("BodyItalic", italic))
            for name, path in reg_list:
                pdfmetrics.registerFont(TTFont(name, str(path)))
            pdfmetrics.registerFontFamily(
                "Body", normal="Body", bold="BodyBold", italic=italic_name, boldItalic="BodyBold"
            )
            return "Body", "BodyBold"
    pdfmetrics.registerFontFamily("Mono", normal="Courier", bold="Courier-Bold")
    return "Helvetica", "Helvetica-Bold"


class Manual(BaseDocTemplate):
    def beforeDocument(self):
        self._heading_number = 0

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ("Chapter", "Entry"):
            level = 0 if flowable.style.name == "Chapter" else 1
            title = flowable.getPlainText()
            if title == "Contents":
                return
            self._heading_number += 1
            key = "heading-" + str(self._heading_number)
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title, key, level, False)
            self.notify("TOCEntry", (level, title, self.page, key))


def build_pdf(markdown):
    body_font, bold_font = fonts()
    if "Mono" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(pdfmetrics.Font("Mono", "Courier", "WinAnsiEncoding"))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("BodyTextManual", fontName=body_font, fontSize=9.5,
                              leading=14, spaceAfter=7, splitLongWords=True))
    styles.add(ParagraphStyle("Chapter", fontName=bold_font, fontSize=19,
                              leading=23, textColor=colors.HexColor("#1a81c2"), spaceAfter=17))
    styles.add(ParagraphStyle("Entry", fontName=bold_font, fontSize=13,
                              leading=17, textColor=colors.HexColor("#1a81c2"), spaceBefore=15,
                              spaceAfter=8, keepWithNext=True))
    styles.add(ParagraphStyle("Field", fontName=bold_font, fontSize=10,
                              leading=14, spaceBefore=8, spaceAfter=4, keepWithNext=True))
    styles.add(ParagraphStyle("CodeManual", fontName="Mono", fontSize=7.4,
                              leading=10.2, leftIndent=7, rightIndent=4,
                              backColor=colors.HexColor("#f0f0f0"), borderPadding=7,
                              spaceBefore=5, spaceAfter=10))
    styles.add(ParagraphStyle("CellManual", fontName=body_font, fontSize=7.3,
                              leading=10.5, splitLongWords=True))
    styles.add(ParagraphStyle("CoverTitle", fontName=bold_font, fontSize=31,
                              leading=37, textColor=colors.HexColor("#87b13f"), spaceAfter=15))
    styles.add(ParagraphStyle("CoverSubtitle", fontName=body_font, fontSize=16,
                              leading=23, spaceAfter=23))

    width, height = A4
    usable = width - 40 * mm
    doc = Manual(str(DOCS / "RESOLVAge-manual.pdf"), pagesize=A4,
                 leftMargin=20 * mm, rightMargin=20 * mm, topMargin=21 * mm,
                 bottomMargin=19 * mm, title="RESOLVAge: User Guide and Reference Manual",
                 author=AUTHOR_NAME, subject="RESOLVAge 1.0.0")

    def furniture(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#dddddd"))
        canvas.setLineWidth(0.5)
        canvas.line(20 * mm, height - 15 * mm, width - 20 * mm, height - 15 * mm)
        canvas.setFont(body_font, 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(20 * mm, height - 12 * mm, "RESOLVAge 1.0.0")
        canvas.drawRightString(width - 20 * mm, height - 12 * mm, "User guide and reference manual")
        canvas.drawString(20 * mm, 11 * mm, f"{RELEASE_DATE} | {AUTHOR_NAME}")
        canvas.drawRightString(width - 20 * mm, 11 * mm, str(document.page))
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="manual", frames=[Frame(doc.leftMargin,
                         doc.bottomMargin, doc.width, doc.height, id="body")], onPage=furniture)])
    story = [
        Spacer(1, 29 * mm),
        Paragraph("RESOLVAge", styles["CoverTitle"]),
        Paragraph("Measurement-aware physiological age from incomplete clinical panels", styles["CoverSubtitle"]),
        Paragraph("User guide and reference manual", styles["CoverSubtitle"]),
        Paragraph(
            f"Version 1.0.0<br/>{RELEASE_DATE}<br/>Author and maintainer: {escape(AUTHOR_CONTACT)}<br/>License: MIT",
            styles["BodyTextManual"],
        ),
        Spacer(1, 10 * mm),
        Paragraph('<link href="https://github.com/hyu020/RESOLVAge">github.com/hyu020/RESOLVAge</link>',
                  styles["BodyTextManual"]),
        PageBreak(),
        Paragraph("Contents", styles["Chapter"]),
    ]
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("TOCMajor", fontName=bold_font, fontSize=10,
                                      leading=16, spaceBefore=7),
                       ParagraphStyle("TOCEntryManual", fontName=body_font, fontSize=8.8,
                                      leading=13, leftIndent=10)]
    story.extend([toc, PageBreak()])
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            i += 1
            code = []
            while i < len(lines) and not lines[i].startswith("```"):
                expanded = lines[i].expandtabs(4)
                code.extend(textwrap.wrap(expanded, width=96, replace_whitespace=False,
                                          drop_whitespace=False) or [""])
                i += 1
            story.append(Preformatted("\n".join(code), styles["CodeManual"]))
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [v.strip() for v in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
                    rows.append([Paragraph(inline(v), styles["CellManual"]) for v in cells])
                i += 1
            ncols = len(rows[0])
            fractions = [0.36, 0.64] if ncols == 2 else ([.15, .31, .19, .10, .25] if ncols == 5 else None)
            if ncols == 3:
                fractions = [.29, .14, .57]
            table = Table(rows, colWidths=[usable * x for x in fractions] if fractions else
                          [usable / ncols] * ncols, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f0f0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, 0), .7, colors.HexColor("#87b13f")),
                ("LINEBELOW", (0, 1), (-1, -1), .3, colors.HexColor("#dddddd")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.extend([table, Spacer(1, 8)])
            continue
        match = re.match(r"^(#{1,3}) (.*)", line)
        if match:
            level, title = len(match[1]), match[2]
            if level == 1:
                if not isinstance(story[-1], PageBreak):
                    story.append(PageBreak())
                story.append(Paragraph(inline(title), styles["Chapter"]))
            else:
                story.append(Paragraph(inline(title), styles["Entry" if level == 2 else "Field"]))
            i += 1
            continue
        if re.match(r"^(- |\d+\. )", line):
            bullet = "• " if line.startswith("- ") else ""
            item_lines = [line[2:].strip() if line.startswith("- ") else line.strip()]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#|```|\||- |\d+\. )", lines[i]):
                item_lines.append(lines[i].strip())
                i += 1
            story.append(Paragraph(bullet + inline(" ".join(item_lines)), styles["BodyTextManual"]))
            continue
        paragraph = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|```|\||- |\d+\. )", lines[i]):
            paragraph.append(lines[i])
            i += 1
        story.append(Paragraph(inline(" ".join(paragraph)), styles["BodyTextManual"]))
    doc.multiBuild(story)


def main():
    header = f"""# Package information

| Field | Value |
|---|---|
| Package | RESOLVAge (`resolvage`) |
| Version | 1.0.0 |
| Date | {RELEASE_DATE} |
| Title | Measurement-aware physiological age from incomplete clinical panels |
| Author and maintainer | {AUTHOR_CONTACT} |
| License | MIT |
| Requires | Python >=3.10; NumPy >=1.24; pandas >=2.0; SciPy >=1.11 |
| Analysis extra | lifelines >=0.28; statsmodels >=0.14 |
| Repository | https://github.com/hyu020/RESOLVAge |

This manual contains a worked user guide, a complete input specification, a statistical
model description and a function reference organized by Description, Usage, Arguments,
Details, Value and Examples.

"""
    parts = [header, vignette_source()]
    for name in ["input-specification.md", "model-description.md", "reference.md"]:
        parts.append((DOCS / name).read_text(encoding="utf-8"))
    manual = "\n\n".join(parts)
    (DOCS / "RESOLVAge-manual.md").write_text(manual, encoding="utf-8", newline="\n")
    build_pdf(manual)
    if shutil.which("pandoc"):
        subprocess.run(["pandoc", str(DOCS / "RESOLVAge-manual.md"), "--standalone",
                        "--toc", "--toc-depth=2", "--number-sections", "--embed-resources",
                        "--css", str(DOCS / "manual.css"), "--metadata",
                        "title=RESOLVAge: User Guide and Reference Manual",
                        "--metadata", f"author={AUTHOR_NAME}", "--metadata", f"date={RELEASE_DATE}",
                        "-o", str(DOCS / "RESOLVAge-manual.html")], check=True)
        html_path = DOCS / "RESOLVAge-manual.html"
        html = html_path.read_text(encoding="utf-8")
        html_path.write_text("\n".join(line.rstrip() for line in html.splitlines()) + "\n",
                             encoding="utf-8", newline="\n")
    print("Built RESOLVAge manual (PDF, Markdown and HTML).")


if __name__ == "__main__":
    main()
