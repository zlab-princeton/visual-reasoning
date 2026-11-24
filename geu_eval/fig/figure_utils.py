"""Shared export helpers for the manuscript figures."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import tempfile


def find_chrome(value=None):
    candidates = [value, os.environ.get("CHROME_BIN"), shutil.which("google-chrome"),
                  shutil.which("chromium"), shutil.which("chromium-browser"),
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise RuntimeError("Chrome/Chromium is required. Pass --chrome PATH or set CHROME_BIN.")


def figure_args(description, browser=False, published_panels=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--chrome", help="Path to Chrome/Chromium (HTML figures only).")
    parser.add_argument("--skip-latex", action="store_true", help="Only render Figure 3(b), without assembling the LaTeX table.")
    if published_panels:
        parser.add_argument("--published-panels", action="store_true", help="Compose Figure 1 from its published vector panels.")
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if browser and not (published_panels and args.published_panels):
        args.chrome = find_chrome(args.chrome)
    return args


def require_arial():
    from matplotlib import font_manager
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError("Install Arial before rendering; a silent substitute would alter the layout.") from exc


def html_pdf(html, pdf, chrome):
    """Print local HTML with its CSS page size and an isolated browser profile."""
    with tempfile.TemporaryDirectory(prefix="paper-figure-chrome-") as profile:
        cmd = [chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               "--allow-file-access-from-files", "--no-first-run", "--no-default-browser-check",
               f"--user-data-dir={profile}", f"--print-to-pdf={pdf}", html.resolve().as_uri()]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode or not pdf.is_file():
            raise RuntimeError(f"HTML export failed for {html.name}: {result.stderr[-2000:]}")
    import pymupdf
    with pymupdf.open(pdf) as doc:
        if len(doc) != 1:
            raise RuntimeError(f"Expected one page for {pdf.name}; got {len(doc)}")


def pdf_preview(pdf, dpi=240):
    import pymupdf
    with pymupdf.open(pdf) as doc:
        doc[0].get_pixmap(dpi=dpi, alpha=False).save(pdf.with_suffix(".png"))


def assemble_teaser(folder, panels):
    """Stack both panels at 5.5 inches wide with the manuscript's 0.10-inch gap."""
    import pymupdf
    width, gap = 5.5 * 72, 0.10 * 72
    with pymupdf.open(panels / "top.pdf") as top, pymupdf.open(panels / "bottom.pdf") as bottom:
        heights = [width * panel[0].rect.height / panel[0].rect.width for panel in (top, bottom)]
        with pymupdf.open() as doc:
            page = doc.new_page(width=width, height=sum(heights) + gap)
            for panel, y, height in ((top, 0, heights[0]), (bottom, heights[0] + gap, heights[1])):
                page.show_pdf_page(pymupdf.Rect(0, y, width, y + height), panel, 0)
            pdf = folder / "fig1.pdf"
            doc.save(pdf)
    pdf_preview(pdf)


def stack_cases(folder):
    """Stack the three case-study rows with the manuscript's panel labels."""
    import pymupdf
    labels = ["(a) correct answers despite flawed helpers",
              "(b) wrong answers: the helper misses the asked region",
              "(c) wrong answers: the helper destroys the evidence"]
    row_height, label_height, gap = 1.46*72, 16, 5
    with pymupdf.open() as doc:
        page = doc.new_page(width=5.5*72, height=3*(row_height+label_height)+2*gap)
        for i, suffix in enumerate("abc"):
            y = i*(row_height+label_height+gap)
            with pymupdf.open(folder / f"fig4{suffix}.pdf") as src:
                page.show_pdf_page(pymupdf.Rect(0,y,5.5*72,y+row_height),src,0)
            label_width = pymupdf.get_text_length(labels[i], fontname="tibo", fontsize=10)
            page.insert_text(((5.5*72-label_width)/2, y+row_height+11),
                             labels[i], fontname="tibo", fontsize=10)
        pdf = folder / "fig4.pdf"
        doc.save(pdf)
    pdf_preview(pdf)


def assemble_policy(folder):
    """Build Figure 3's table and plot together using XeLaTeX."""
    import pymupdf
    from PIL import Image, ImageChops
    engine = shutil.which("xelatex")
    if not engine:
        raise RuntimeError("XeLaTeX is required for Figure 3(a); install TeX Live or use --skip-latex for panel (b) only.")
    source = Path(__file__).resolve().parent / "fig3"
    with tempfile.TemporaryDirectory(prefix="paper-figure-tex-") as tmp:
        tmp = Path(tmp)
        for name in ["figure3.tex", "panel_a.tex"]:
            shutil.copy2(source/name, tmp/name)
        for name in ["fig3b-legend.pdf", "fig3b-ticks.pdf", "fig3b-plot.pdf"]:
            shutil.copy2(folder/name, tmp/name)
        result = subprocess.run([engine,"-interaction=nonstopmode","-halt-on-error","figure3.tex"],
                                cwd=tmp, capture_output=True,text=True,timeout=120)
        if result.returncode:
            raise RuntimeError("Figure 3 LaTeX export failed:\n" + result.stdout[-3000:])
        with pymupdf.open(tmp/"figure3.pdf") as doc:
            if len(doc)!=1:
                raise RuntimeError("Figure 3 did not fit on one page.")
            page=doc[0]
            pix=page.get_pixmap(matrix=pymupdf.Matrix(2,2),alpha=False)
            img=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
            bbox=ImageChops.difference(img,Image.new("RGB",img.size,"white")).getbbox()
            if bbox:
                page.set_cropbox(pymupdf.Rect(0,max(0,bbox[1]/2-8),page.rect.width,min(page.rect.height,bbox[3]/2+8)))
            doc.save(folder/"fig3.pdf")
    pdf_preview(folder/"fig3.pdf")
