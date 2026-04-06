"""
ocr_engine.py — PaddleOCR-VL wrapper (Tier 1).

This is the core OCR module. It wraps PaddleOCR-VL-1.5, which is currently
the SOTA open-source OCR model (94.5% on OmniDocBench, 0.9B parameters).

PaddleOCR-VL replaces the original pipeline's:
- Doctr pretrained model
- Custom grid-based spatial reconstruction (visualize_to_text_file)
- Most GPT-4o reformatting calls

It handles text, tables, formulas, and layout preservation natively.

The module provides two interfaces:
1. PaddleOCR-VL via the paddleocr Python API (recommended)
2. PaddleOCR-VL via HuggingFace Transformers (fallback if paddleocr isn't installed)
"""

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    """Result from OCR processing of a single page."""
    text: str                          # Full extracted text
    markdown: str                      # Markdown-formatted output
    tables: list[str] = field(default_factory=list)  # Extracted tables as markdown
    confidence: float = 0.0            # Overall confidence score (0-1)
    has_tables: bool = False           # Whether tables were detected
    raw_output: dict = field(default_factory=dict)  # Raw model output for debugging


class PaddleOCREngine:
    """
    Wrapper around PaddleOCR-VL for document parsing.

    Usage:
        engine = PaddleOCREngine(device="gpu")
        result = engine.extract(image_array)
        print(result.text)
        print(result.tables)
    """

    def __init__(self, device: str = "gpu", use_flash_attn: bool = True):
        """
        Initialize the OCR engine.

        Args:
            device: "gpu" or "cpu". GPU is ~10x faster.
            use_flash_attn: Use Flash Attention 2 for reduced VRAM (3.3GB vs 45GB).
        """
        self.device = device
        self.use_flash_attn = use_flash_attn
        self._pipeline = None
        self._model = None
        self._processor = None
        self._backend = None  # "paddleocr" or "transformers"

    def _load_paddleocr(self):
        """Load PaddleOCR-VL via the paddleocr Python API."""
        try:
            from paddleocr import PaddleOCRVL

            device_str = f"{self.device}:0" if self.device == "gpu" else "cpu"
            self._pipeline = PaddleOCRVL(device=device_str)
            self._backend = "paddleocr"
            logger.info("Loaded PaddleOCR-VL via paddleocr API")
            return True
        except ImportError:
            logger.warning("paddleocr not installed, falling back to transformers")
            return False

    def _load_transformers(self):
        """Load PaddleOCR-VL via HuggingFace Transformers."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor

            model_name = "PaddlePaddle/PaddleOCR-VL"

            self._processor = AutoProcessor.from_pretrained(
                model_name, trust_remote_code=True
            )

            load_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.bfloat16,
            }
            if self.use_flash_attn:
                load_kwargs["attn_implementation"] = "flash_attention_2"

            device_map = "auto" if self.device == "gpu" else "cpu"
            load_kwargs["device_map"] = device_map

            self._model = AutoModelForCausalLM.from_pretrained(
                model_name, **load_kwargs
            )
            self._backend = "transformers"
            logger.info("Loaded PaddleOCR-VL via transformers")
            return True
        except Exception as e:
            logger.error(f"Failed to load PaddleOCR-VL via transformers: {e}")
            return False

    def load(self):
        """Load the OCR model. Tries paddleocr first, then transformers."""
        if self._backend is not None:
            return  # Already loaded

        if not self._load_paddleocr():
            if not self._load_transformers():
                raise RuntimeError(
                    "Could not load PaddleOCR-VL. Install either:\n"
                    "  pip install paddleocr[doc-parser]\n"
                    "  OR\n"
                    "  pip install transformers torch"
                )

    def extract(self, image: np.ndarray) -> OCRResult:
        """
        Extract text and tables from a page image.

        Args:
            image: HxWxC numpy array (RGB).

        Returns:
            OCRResult with text, markdown, tables, and confidence.
        """
        self.load()

        if self._backend == "paddleocr":
            return self._extract_paddleocr(image)
        else:
            return self._extract_transformers(image)

    def _extract_paddleocr(self, image: np.ndarray) -> OCRResult:
        """Extract using paddleocr API."""
        # Save image to temp file (paddleocr expects file path)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            Image.fromarray(image).save(f.name, "JPEG")
            temp_path = f.name

        try:
            output = self._pipeline.predict(temp_path)

            full_text = ""
            markdown = ""
            tables = []

            for res in output:
                # Extract markdown output
                if hasattr(res, "save_to_markdown"):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        res.save_to_markdown(save_path=tmpdir)
                        md_files = list(Path(tmpdir).glob("*.md"))
                        if md_files:
                            markdown = md_files[0].read_text(encoding="utf-8")

                # Extract JSON for detailed parsing
                if hasattr(res, "save_to_json"):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        res.save_to_json(save_path=tmpdir)
                        json_files = list(Path(tmpdir).glob("*.json"))
                        if json_files:
                            import json
                            raw = json.loads(json_files[0].read_text(encoding="utf-8"))

            # Parse tables from markdown
            if markdown:
                tables = _extract_tables_from_markdown(markdown)
                full_text = _strip_markdown(markdown)

            # Estimate confidence based on output completeness
            confidence = _estimate_confidence(full_text, image.shape)

            return OCRResult(
                text=full_text,
                markdown=markdown,
                tables=tables,
                confidence=confidence,
                has_tables=len(tables) > 0,
                raw_output={"backend": "paddleocr"},
            )
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def _extract_transformers(self, image: np.ndarray) -> OCRResult:
        """Extract using HuggingFace Transformers."""
        import torch

        pil_image = Image.fromarray(image)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": "OCR:"},
                ],
            }
        ]

        # Process inputs
        text_input = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[text_input], images=[pil_image], return_tensors="pt"
        )

        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.inference_mode():
            generated_ids = self._model.generate(**inputs, max_new_tokens=4096)

        # Decode output
        output_text = self._processor.batch_decode(
            generated_ids[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )[0]

        tables = _extract_tables_from_markdown(output_text)
        confidence = _estimate_confidence(
            _strip_markdown(output_text), image.shape
        )

        return OCRResult(
            text=_strip_markdown(output_text),
            markdown=output_text,
            tables=tables,
            confidence=confidence,
            has_tables=len(tables) > 0,
            raw_output={"backend": "transformers"},
        )


def _extract_tables_from_markdown(markdown: str) -> list[str]:
    """Extract markdown tables from OCR output."""
    tables = []
    current_table = []
    in_table = False

    for line in markdown.split("\n"):
        if "|" in line and line.strip().startswith("|"):
            in_table = True
            current_table.append(line)
        else:
            if in_table and current_table:
                tables.append("\n".join(current_table))
                current_table = []
            in_table = False

    if current_table:
        tables.append("\n".join(current_table))

    return tables


def _strip_markdown(markdown: str) -> str:
    """Strip markdown formatting to get plain text."""
    import re
    text = markdown
    text = re.sub(r"#{1,6}\s+", "", text)  # Headers
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)  # Bold
    text = re.sub(r"\*(.*?)\*", r"\1", text)  # Italic
    text = re.sub(r"`(.*?)`", r"\1", text)  # Inline code
    return text.strip()


def _estimate_confidence(text: str, image_shape: tuple) -> float:
    """
    Estimate OCR confidence based on output characteristics.

    Heuristic: compare text density to image size. A mostly-empty output
    from a large image suggests the OCR struggled.
    """
    if not text.strip():
        return 0.0

    # Text density: characters per pixel
    total_pixels = image_shape[0] * image_shape[1]
    char_count = len(text.strip())

    # Expected: ~1 char per 500-2000 pixels for a typical document
    expected_density = total_pixels / 1000.0
    actual_ratio = char_count / max(expected_density, 1)

    # Clamp between 0 and 1
    confidence = min(max(actual_ratio, 0.0), 1.0)

    # Boost confidence if text looks well-formed (has spaces, newlines)
    word_count = len(text.split())
    if word_count > 10:
        confidence = min(confidence + 0.1, 1.0)

    return round(confidence, 3)
