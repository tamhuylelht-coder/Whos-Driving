"""Turn report/report.md into report/Whos_Driving_Report.pdf.

Install once:  python -m pip install -r report/requirements-report.txt
Run:           python report/build_report.py

Edit report.md, then run this script again to refresh the PDF.
A picture is written as ![short description](figures/name.png), with its caption on the next
paragraph as *Figure 1. The caption.*
"""

import re
import sys
from pathlib import Path

import markdown
import matplotlib
from reportlab.lib.fonts import addMapping
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from xhtml2pdf import pisa
from xhtml2pdf.default import DEFAULT_FONT

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "report.md"
OUTPUT = HERE / "Whos_Driving_Report.pdf"

CSS = """
@page {
    size: a4 portrait;
    margin: 2cm 2cm 2.2cm 2cm;
    @frame footer { -pdf-frame-content: footer; bottom: 0.8cm; left: 2cm; right: 2cm; height: 0.8cm; }
}
body { font-family: reportsans; font-size: 9.5pt; line-height: 1.45; color: #222222; }
h1 { font-size: 21pt; margin: 0 0 4pt 0; }
h2 { font-size: 15pt; margin: 16pt 0 4pt 0; color: #1f3a5f; -pdf-keep-with-next: true; }
h3 { font-size: 12pt; margin: 11pt 0 3pt 0; -pdf-keep-with-next: true; }
h4 { font-size: 10pt; margin: 8pt 0 2pt 0; -pdf-keep-with-next: true; }
p { margin: 0 0 6pt 0; }
li { margin: 0 0 3pt 0; }
a { color: #1a56a0; text-decoration: none; }
code { font-family: reportsans; background-color: #f0f0f0; }
table { margin: 4pt 0 8pt 0; }
th { background-color: #e8edf3; font-weight: bold; text-align: left; }
th, td { border: 0.5pt solid #bbbbbb; padding: 3pt 4pt 2pt 4pt; font-size: 8.5pt; vertical-align: top; }
.figure { text-align: center; margin: 6pt 0 0 0; -pdf-keep-with-next: true; }
.caption { font-size: 8.5pt; color: #555555; margin: 0 0 10pt 0; }
#footer { text-align: center; font-size: 8pt; color: #777777; }
"""


def register_font() -> None:
    """Use the DejaVu Sans files that ship with matplotlib, so accents print the same everywhere."""
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    styles = {(0, 0): "DejaVuSans", (1, 0): "DejaVuSans-Bold",
              (0, 1): "DejaVuSans-Oblique", (1, 1): "DejaVuSans-BoldOblique"}
    for (bold, italic), name in styles.items():
        pdfmetrics.registerFont(TTFont(name, str(folder / f"{name}.ttf")))
        addMapping("reportsans", bold, italic, name)
    DEFAULT_FONT["reportsans"] = "reportsans"


def set_column_widths(html: str) -> str:
    """Give each table column a width that follows its longest text (the PDF library makes them equal)."""
    def fix(match: re.Match) -> str:
        table = match.group(0)
        rows = [re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, flags=re.S)
                for row in re.findall(r"<tr>(.*?)</tr>", table, flags=re.S)]
        longest = [max(len(re.sub(r"<[^>]+>", "", cell)) for cell in column) for column in zip(*rows)]
        weights = [min(max(length, 12), 60) for length in longest]
        widths = [100 * weight / sum(weights) for weight in weights]
        for width in widths:
            table = table.replace("<th>", f'<th width="{width:.0f}%">', 1)
        return table
    return re.sub(r"<table>.*?</table>", fix, html, flags=re.S)


def place_figures(html: str) -> str:
    """Show each picture at page width, with the "Figure 1. ..." line below it as a small caption."""
    html = re.sub(r'<p><img alt="[^"]*" src="([^"]*)" ?/?></p>',
                  r'<p class="figure"><img src="\1" style="width: 15.5cm;" /></p>', html)
    return re.sub(r"<p><em>(Figure \d+\..*?)</em></p>", r'<p class="caption">\1</p>', html, flags=re.S)


def find_file(uri: str, _rel: str) -> str:
    """Picture paths in report.md are relative to the report folder."""
    return uri if uri.startswith(("http:", "https:", "data:")) else str(HERE / uri)


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    missing = [path for path in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text) if not (HERE / path).exists()]
    if missing:
        sys.exit("Missing pictures:\n  " + "\n  ".join(missing))

    register_font()
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    body = place_figures(set_column_widths(body))
    footer = '<div id="footer">Page <pdf:pagenumber /> of <pdf:pagecount /></div>'
    page = f"<html><head><style>{CSS}</style></head><body>{footer}{body}</body></html>"

    with OUTPUT.open("wb") as file:
        result = pisa.CreatePDF(page, dest=file, link_callback=find_file, encoding="utf-8")
    if result.err:
        sys.exit("The PDF could not be built. Check the messages above.")
    print(f"Saved {OUTPUT.name}")


if __name__ == "__main__":
    main()
