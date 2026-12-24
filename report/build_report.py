"""Turn report/report.md into report/Whos_Driving_Report.pdf.

Install once:  python -m pip install -r report/requirements-report.txt
Run:           python report/build_report.py

The course format is 12 pt Times New Roman with 2.5 cm margins, and at most 10 pages for the main report.
The script stops if the main report or one of the extra pages is too long.

In report.md:
- a picture is ![short description](figures/name.png "12cm"), where 12cm is its width on the page,
  with its caption in the next paragraph as *Figure 1. The caption.*
- <!-- new page --> starts a new page
"""

import os
import re
import sys
from pathlib import Path

import markdown
from pypdf import PdfReader
from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from xhtml2pdf import pisa
from xhtml2pdf.default import DEFAULT_FONT

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "report.md"
OUTPUT = HERE / "Whos_Driving_Report.pdf"

MAIN_PAGES = 10
FIRST_EXTRA = "Team information"          # the first heading after the main report
EXTRA_PAGES = {"Team information": 1, "Individual reflections": 3, "References": 1}

CSS = """
@page {
    size: a4 portrait;
    margin: 2.5cm 2.5cm 2.5cm 2.5cm;
    @frame footer { -pdf-frame-content: footer; bottom: 1cm; left: 2.5cm; right: 2.5cm; height: 0.8cm; }
}
body { font-family: reportfont; font-size: 12pt; line-height: 1.12; color: #000000; }
h1 { font-size: 20pt; margin: 0 0 2pt 0; }
h2 { font-size: 15pt; margin: 9pt 0 3pt 0; color: #1f3a5f; -pdf-keep-with-next: true; }
h3 { font-size: 12.5pt; margin: 6pt 0 2pt 0; color: #1f3a5f; -pdf-keep-with-next: true; }
p { margin: 0 0 5pt 0; }
ul, ol { margin: 0 0 4pt 0; }
li { margin: 0 0 1pt 0; }
a { color: #1a56a0; text-decoration: none; }
code { font-family: reportfont; }
table { margin: 2pt 0 6pt 0; }
th { background-color: #e8edf3; font-weight: bold; text-align: left; }
th, td { border: 0.5pt solid #bbbbbb; padding: 2pt 4pt 1pt 4pt; font-size: 10.5pt; vertical-align: top; }
.figure { text-align: center; margin: 3pt 0 0 0; -pdf-keep-with-next: true; }
.caption { font-size: 10.5pt; color: #333333; margin: 0 0 6pt 0; }
#footer { text-align: center; font-size: 9pt; color: #555555; }
"""


def register_font() -> None:
    """Times New Roman if this computer has it. Otherwise the PDF's own Times, which has the same letter widths."""
    folders = ["C:/Windows/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
               "/usr/share/fonts/truetype/msttcorefonts"]
    styles = {(0, 0): ("times.ttf", "Times New Roman.ttf", "Times_New_Roman.ttf", "Times-Roman"),
              (1, 0): ("timesbd.ttf", "Times New Roman Bold.ttf", "Times_New_Roman_Bold.ttf", "Times-Bold"),
              (0, 1): ("timesi.ttf", "Times New Roman Italic.ttf", "Times_New_Roman_Italic.ttf", "Times-Italic"),
              (1, 1): ("timesbi.ttf", "Times New Roman Bold Italic.ttf", "Times_New_Roman_Bold_Italic.ttf", "Times-BoldItalic")}
    for (bold, italic), (*files, builtin) in styles.items():
        found = next((Path(d) / f for d in folders for f in files if (Path(d) / f).exists()), None)
        name = builtin
        if found:
            name = f"TimesNewRoman{bold}{italic}"
            pdfmetrics.registerFont(TTFont(name, str(found)))
        addMapping("reportfont", bold, italic, name)
    DEFAULT_FONT["reportfont"] = "reportfont"


def set_column_widths(html: str) -> str:
    """Give each table column a width that follows its longest text (the PDF library makes them equal)."""
    def fix(match: re.Match) -> str:
        table = match.group(0)
        rows = [re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, flags=re.S)
                for row in re.findall(r"<tr>(.*?)</tr>", table, flags=re.S)]
        longest = [max(len(re.sub(r"<[^>]+>", "", cell)) for cell in column) for column in zip(*rows)]
        words = [max(len(word) for cell in column for word in re.sub(r"<[^>]+>", "", cell).split() or [""]) for column in zip(*rows)]
        weights = [max(min(length, 60), 12, 2 * word) for length, word in zip(longest, words)]      # a long word needs room
        for weight in weights:
            table = table.replace("<th>", f'<th width="{100 * weight / sum(weights):.0f}%">', 1)
        return table
    return re.sub(r"<table>.*?</table>", fix, html, flags=re.S)


def place_figures(html: str) -> str:
    """Show each picture at its given width, with the "Figure 1. ..." line below it as a small caption."""
    html = re.sub(r'<p><img alt="[^"]*" src="([^"]*)" title="([^"]*)" ?/?></p>',
                  r'<p class="figure"><img src="\1" style="width: \2;" /></p>', html)
    return re.sub(r"<p><em>(Figure \w+\..*?)</em></p>", r'<p class="caption">\1</p>', html, flags=re.S)


def find_file(uri: str, _rel: str) -> str:
    """Picture paths in report.md are relative to the report folder."""
    return uri if uri.startswith(("http:", "https:", "data:")) else str(HERE / uri)


def check_pages() -> None:
    """Stop if a part of the report is longer than the course allows."""
    pages = [page.extract_text() for page in PdfReader(OUTPUT).pages]
    start = {}
    for title in EXTRA_PAGES:
        found = [i for i, text in enumerate(pages) if title in [line.strip() for line in text.splitlines()]]
        if not found:
            sys.exit(f"The part '{title}' does not start on its own page.")
        start[title] = found[0]
    main_pages = start[FIRST_EXTRA]
    print(f"Main report: {main_pages} pages (limit {MAIN_PAGES}) | whole PDF: {len(pages)} pages")
    if main_pages > MAIN_PAGES:
        sys.exit("The main report is too long.")
    ends = sorted(start.values()) + [len(pages)]
    for title, first in start.items():
        length = ends[ends.index(first) + 1] - first
        if length > EXTRA_PAGES[title]:
            sys.exit(f"'{title}' has {length} pages, the limit is {EXTRA_PAGES[title]}.")


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    missing = [path for path in re.findall(r'!\[[^\]]*\]\((\S+)', text) if not (HERE / path).exists()]
    if missing:
        sys.exit("Missing pictures:\n  " + "\n  ".join(missing))

    register_font()
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    body = place_figures(set_column_widths(body)).replace("<!-- new page -->", "<pdf:nextpage />")
    footer = '<div id="footer">Page <pdf:pagenumber /> of <pdf:pagecount /></div>'
    page = f"<html><head><style>{CSS}</style></head><body>{footer}{body}</body></html>"

    os.chdir(HERE)          # the PDF library reads pictures only from the folder it runs in
    with OUTPUT.open("wb") as file:
        result = pisa.CreatePDF(page, dest=file, link_callback=find_file, encoding="utf-8")
    if result.err:
        sys.exit("The PDF could not be built. Check the messages above.")
    wanted, placed = body.count("<img "), sum(len(page.images) for page in PdfReader(OUTPUT).pages)
    if placed != wanted:
        sys.exit(f"The PDF shows {placed} of {wanted} pictures.")
    print(f"Saved {OUTPUT.name} with {placed} pictures")
    check_pages()


if __name__ == "__main__":
    main()
