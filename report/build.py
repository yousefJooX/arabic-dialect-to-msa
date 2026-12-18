"""Build report/REPORT.pdf from report/report.typ (Typst), and optional PNG page previews.

usage:  uv run python docs/tools/make_figures.py --paper              # figures -> report/figures/
        uv run --no-project --with typst python report/build.py      # -> report/REPORT.pdf
        uv run --no-project --with typst python report/build.py --png DIR   # also page PNGs in DIR
"""

import sys
from pathlib import Path

import typst

HERE = Path(__file__).resolve().parent


def main() -> None:
    source = HERE / "report.typ"
    pdf = HERE / "REPORT.pdf"
    typst.compile(str(source), output=str(pdf), root=str(HERE))
    print("wrote", pdf)
    if "--png" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--png") + 1])
        out.mkdir(parents=True, exist_ok=True)
        typst.compile(str(source), output=str(out / "page-{p}.png"), format="png", ppi=110, root=str(HERE))
        print("previews in", out)


if __name__ == "__main__":
    main()
