"""Figure 2: render the editable HTML framework."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_utils import figure_args, html_pdf, pdf_preview
if __name__ == "__main__":
    args = figure_args(__doc__, browser=True)
    pdf = args.out_dir / "fig2.pdf"
    html_pdf(Path(__file__).with_name("source.html"), pdf, args.chrome)
    pdf_preview(pdf)
