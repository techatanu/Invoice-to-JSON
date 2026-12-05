"""Render a SynthInvoice: Jinja2 HTML -> PDF (WeasyPrint) -> PIL image (pdfium).

No browser involved, so it runs anywhere WeasyPrint's pango/cairo libraries exist.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image

from invoice2json.corpora.gst_synth.generate import SynthInvoice

_env = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    autoescape=select_autoescape(["html"]),
)


def render_html(inv: SynthInvoice) -> str:
    return _env.get_template(f"{inv.template}.html").render(v=inv.view)


def html_to_image(html: str, dpi: int = 200) -> Image.Image:
    """First page as RGB, with blank space below the content trimmed off."""
    from weasyprint import HTML  # imported lazily: it is slow and needs system libraries

    pdf = pdfium.PdfDocument(HTML(string=html).write_pdf())
    img = pdf[0].render(scale=dpi / 72).to_pil().convert("RGB")
    return _trim_bottom(img, margin=int(dpi * 0.3))


def _trim_bottom(img: Image.Image, margin: int) -> Image.Image:
    ink = np.asarray(img.convert("L")) < 245
    rows = np.flatnonzero(ink.any(axis=1))
    if rows.size == 0:
        return img
    return img.crop((0, 0, img.width, min(img.height, rows[-1] + margin)))
