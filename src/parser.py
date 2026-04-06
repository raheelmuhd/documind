"""
parser.py — PDF to page images extraction.

Takes a PDF file and renders each page as a high-resolution image using PyMuPDF.
This is the entry point of the pipeline: everything downstream works on page images.

Why PyMuPDF (fitz)?
- Renders pages at arbitrary DPI via zoom matrices
- Handles corrupted/malformed PDFs gracefully
- Much faster than pdf2image/poppler for batch processing
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import fitz  # PyMuPDF
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class PageImage:
    """A single page extracted from a PDF as an image."""
    page_number: int
    image: np.ndarray          # HxWxC numpy array (RGB)
    width: int
    height: int
    source_pdf: str

    @property
    def pil_image(self) -> Image.Image:
        """Convert to PIL Image for display or saving."""
        return Image.fromarray(self.image)


def extract_pages(
    pdf_path: str | Path,
    zoom: float = 3.5,
    dpi: int | None = None,
) -> list[PageImage]:
    """
    Extract all pages from a PDF as high-resolution images.

    Args:
        pdf_path: Path to the PDF file.
        zoom: Zoom factor for rendering. 3.5 = ~250 DPI for a standard page.
              Higher zoom = better OCR accuracy but more memory.
        dpi: If provided, overrides zoom. Calculates zoom to achieve target DPI.

    Returns:
        List of PageImage objects, one per page.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if dpi is not None:
        # Standard PDF is 72 DPI, so zoom = target_dpi / 72
        zoom = dpi / 72.0

    pages = []
    pdf_doc = fitz.open(str(pdf_path))

    logger.info(f"Extracting {len(pdf_doc)} pages from {pdf_path.name} (zoom={zoom:.1f})")

    for page_num in range(len(pdf_doc)):
        page = pdf_doc[page_num]
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)

        # Convert to numpy array (RGB)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )

        # Ensure RGB (some PDFs render as RGBA or grayscale)
        if pix.n == 4:
            img = img[:, :, :3]  # Drop alpha channel
        elif pix.n == 1:
            img = np.stack([img.squeeze()] * 3, axis=-1)  # Grayscale to RGB

        pages.append(PageImage(
            page_number=page_num + 1,
            image=img,
            width=pix.width,
            height=pix.height,
            source_pdf=str(pdf_path),
        ))

    pdf_doc.close()
    logger.info(f"Extracted {len(pages)} pages from {pdf_path.name}")
    return pages


def extract_pages_lazy(
    pdf_path: str | Path,
    zoom: float = 3.5,
) -> Iterator[PageImage]:
    """
    Lazily extract pages one at a time (memory-efficient for large PDFs).

    Yields PageImage objects one by one instead of loading all into memory.
    Use this for PDFs with 100+ pages.
    """
    pdf_path = Path(pdf_path)
    pdf_doc = fitz.open(str(pdf_path))

    for page_num in range(len(pdf_doc)):
        page = pdf_doc[page_num]
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)

        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        if pix.n == 4:
            img = img[:, :, :3]
        elif pix.n == 1:
            img = np.stack([img.squeeze()] * 3, axis=-1)

        yield PageImage(
            page_number=page_num + 1,
            image=img,
            width=pix.width,
            height=pix.height,
            source_pdf=str(pdf_path),
        )

    pdf_doc.close()
