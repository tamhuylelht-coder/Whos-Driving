"""Turn report/report.md into report/Whos_Driving_Report.pdf.

Install once:  python -m pip install -r report/requirements-report.txt
Run:           python report/build_report.py

The report uses 12 pt Times New Roman with 2 cm margins. The course allows at most 10 pages for the main report.
The script stops if the main report, or the extra parts together, are too long.
References follow IEEE style, numbered in the order first cited.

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
from xhtml2pdf.xhtml2pdf_reportlab import PmlTable

PmlTable.split = lambda self, width, height: []      # a table moves to the next page whole, never cut in two

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "report.md"
OUTPUT = HERE / "Whos_Driving_Report.pdf"

MAIN_PAGES = 10
EXTRA_PARTS = ["Team contribution statement", "Individual reflections", "References", "Appendix", "Bonus stage"]
MAX_EXTRA_PAGES = 7      # their page allowances added together: 1 + 3 + 1 + 1 + 1

CSS = """
@page {
    size: a4 portrait;
    margin: 2cm 2cm 2cm 2cm;
    @frame footer { -pdf-frame-content: footer; bottom: 0.7cm; left: 2cm; right: 2cm; height: 0.8cm; }
}
body { font-family: reportfont; font-size: 12pt; line-height: 1.08; color: #000000; text-align: justify; }
h1 { font-size: 20pt; margin: 0 0 6pt 0; text-align: center; }
h2 { font-size: 16pt; margin: 6pt 0 3pt 0; -pdf-keep-with-next: true; }
h2.ruled { border-top: 0.75pt solid #000000; padding-top: 5pt; }
h3 { font-size: 13.5pt; margin: 4pt 0 2pt 0; -pdf-keep-with-next: true; }
h4 { font-size: 12pt; margin: 2pt 0 1pt 0; -pdf-keep-with-next: true; }
hr { color: #000000; height: 0.75pt; margin: 1pt 0 3pt 0; }
p { margin: 0 0 4pt 0; }
ul, ol { margin: 0 0 4pt 0; }
li { margin: 0 0 1pt 0; }
ol li { text-align: left; }
.lead { -pdf-keep-with-next: true; }
a { color: #1a56a0; text-decoration: none; }
code { font-family: reportfont; }
table { margin: 1pt 0 5pt 0; }
th { background-color: #f0f0f0; font-weight: bold; }
th, td { border: 0.75pt solid #000000; padding: 1.5pt 5pt 0.5pt 5pt; font-size: 10pt; vertical-align: top; text-align: left; }
.figure { text-align: center; margin: 3pt 0 0 0; -pdf-keep-with-next: true; }
.caption { font-size: 10.5pt; color: #333333; margin: 0 0 6pt 0; text-align: center; }
.reference { margin: 0 0 0 0.9cm; text-indent: -0.9cm; text-align: left; font-size: 11pt; }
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


def rule_sections(html: str) -> str:
    """Draw a line above each section heading, and keep a lead-in sentence with its list or table."""
    html = re.sub(r"<p>((?:(?!</p>).)*)</p>(\s*<table>)", r'<p class="lead">\1</p>\2', html, flags=re.S)
    html = re.sub(r"<p>((?:(?!</p>).)*:)</p>(\s*<[uo]l>)", r'<p class="lead">\1</p>\2', html, flags=re.S)
    pages = []
    for page in html.split("<pdf:nextpage />"):
        opening = page.lstrip().startswith("<h2>")
        ruled = page.replace("<h2>", '<h2 class="ruled">')
        pages.append(ruled.replace('<h2 class="ruled">', "<h2>", 1) if opening else ruled)
    return "<pdf:nextpage />".join(pages)


def hang_references(html: str) -> str:
    """Every entry under References has a hanging indent."""
    return re.sub(r"(<h2[^>]*>[\d. ]*References</h2>)(.*?)(?=<h2|<pdf:nextpage)",
                  lambda match: match.group(1) + match.group(2).replace("<p>", '<p class="reference">'), html, flags=re.S)


def find_file(uri: str, _rel: str) -> str:
    """Picture paths in report.md are relative to the report folder."""
    return uri if uri.startswith(("http:", "https:", "data:")) else str(HERE / uri)


def check_pages() -> None:
    """Stop if the report is longer than the course allows. Only the appendix starts on a new page."""
    pages = [page.extract_text() for page in PdfReader(OUTPUT).pages]
    start = {}
    for title in EXTRA_PARTS:
        for number, text in enumerate(pages):
            lines = [re.sub(r"^\d+\.\s*", "", line.strip()) for line in text.splitlines() if line.strip()]
            lines = [line for line in lines if not re.fullmatch(r"Page \d*", line)]
            if title in lines:
                start[title] = (number, lines.index(title) == 0)          # page, and whether it is at the top
        if title not in start:
            sys.exit(f"The part '{title}' is missing.")
    if not start["Appendix"][1]:
        sys.exit("The appendix does not start on its own page.")
    page, at_top = start[EXTRA_PARTS[0]]
    main_pages = page if at_top else page + 1          # the main report may end part way down a page
    print(f"Main report: {main_pages} pages (limit {MAIN_PAGES}) | whole PDF: {len(pages)} pages")
    if main_pages > MAIN_PAGES:
        sys.exit("The main report is too long.")
    if len(pages) - main_pages > MAX_EXTRA_PAGES:
        sys.exit("The extra parts are too long.")


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    missing = [path for path in re.findall(r'!\[[^\]]*\]\((\S+)', text) if not (HERE / path).exists()]
    if missing:
        sys.exit("Missing pictures:\n  " + "\n  ".join(missing))

    register_font()
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    body = place_figures(set_column_widths(body)).replace("<!-- new page -->", "<pdf:nextpage />")
    body = hang_references(rule_sections(body))
    footer = '<div id="footer">Page <pdf:pagenumber /></div>'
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
