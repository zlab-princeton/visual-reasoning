"""Render the four arXiv results tables as closely cropped vector PDFs and PNGs."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import pymupdf

TABLES = ("main_results_1", "main_results_2", "extended_visual_scaling", "matched_helpers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    dest = args.out_dir.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent
    engine = shutil.which("xelatex")
    if not engine:
        raise SystemExit("Install XeLaTeX to render the tables.")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for file in source.glob("*.tex"):
            shutil.copyfile(file, tmp / file.name)
        pages = "\n\\clearpage\n".join(r"\input{" + name + "}" for name in TABLES)
        tex = (
            r"""\documentclass[10pt]{article}
\usepackage[paperwidth=7.5in,paperheight=11in,textwidth=5.5in,top=1in]{geometry}
\usepackage{times,graphicx,booktabs,environ}
\usepackage[table]{xcolor}
\usepackage{pgf}
\usepackage[OT1]{fontenc}
\makeatletter
\def\normalsize{\@setsize\normalsize{11pt}\xpt\@xpt}
\makeatother
\input{table_style}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\begin{document}
"""
            + pages
            + "\n\\end{document}\n"
        )
        (tmp / "tables.tex").write_text(tex)
        result = subprocess.run(
            [engine, "-interaction=nonstopmode", "-halt-on-error", "tables.tex"],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stdout[-2500:])
        with pymupdf.open(tmp / "tables.pdf") as doc:
            if len(doc) != len(TABLES):
                raise ValueError("A table did not fit on one page.")
            for page, name in zip(doc, TABLES):
                rules = [
                    d["rect"]
                    for d in page.get_drawings()
                    if abs(d["rect"].width - 396) < 1 and d["rect"].height < 1.5
                ]
                if len(rules) < 3:
                    raise ValueError(f"Could not locate the table rules in {name}")
                rect = pymupdf.Rect(rules[0])
                for rule in rules[1:]:
                    rect = pymupdf.Rect(
                        min(rect.x0, rule.x0),
                        min(rect.y0, rule.y0),
                        max(rect.x1, rule.x1),
                        max(rect.y1, rule.y1),
                    )
                rect += (-3, -3, 3, 3)
                with pymupdf.open() as cropped:
                    out = cropped.new_page(width=rect.width, height=rect.height)
                    out.show_pdf_page(out.rect, doc, page.number, clip=rect)
                    cropped.save(dest / f"{name}.pdf")
                    out.get_pixmap(dpi=300, alpha=False).save(dest / f"{name}.png")


if __name__ == "__main__":
    main()
