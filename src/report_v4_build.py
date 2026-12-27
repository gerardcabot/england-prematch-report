import importlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.image import imread

from report_v4_style import DPI, OUTPUT_DIR, PAGE_SIZE, PREVIEW_DIR

PAGE_NUMBERS = range(1, 11)
PDF_FILE = OUTPUT_DIR / "england_prematch_report.pdf"


def generate_pages() -> None:
    for number in PAGE_NUMBERS:
        (PREVIEW_DIR / f"page_{number:02d}.png").unlink(missing_ok=True)
        importlib.import_module(f"report_v4_page_{number:02d}").main()


def write_pdf() -> int:
    with PdfPages(PDF_FILE, metadata={"CreationDate": None}) as pdf:
        for number in PAGE_NUMBERS:
            figure = plt.figure(figsize=PAGE_SIZE, dpi=DPI)
            ax = figure.add_axes((0, 0, 1, 1))
            ax.imshow(imread(PREVIEW_DIR / f"page_{number:02d}.png"), aspect="auto", interpolation="none")
            ax.axis("off")
            pdf.savefig(figure)
            plt.close(figure)
        return pdf.get_pagecount()


def main() -> None:
    generate_pages()
    pages = write_pdf()
    if pages != len(PAGE_NUMBERS):
        raise ValueError(f"The PDF has {pages} pages, expected {len(PAGE_NUMBERS)}")
    print(f"Wrote {pages} pages to {PDF_FILE.name}")


if __name__ == "__main__":
    main()
