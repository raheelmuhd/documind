"""
pipeline.py — Main orchestrator that ties all tiers together.

This is the brain of DocuMind. It coordinates:
1. PDF parsing (parser.py)
2. Quality assessment (quality.py)
3. Image enhancement for degraded scans (enhancer.py)
4. OCR extraction via PaddleOCR-VL (ocr_engine.py)
5. LLM verification for low-confidence pages (llm_verifier.py)
6. Export to various formats (exporter.py)
7. Search indexing (search.py)

The tiered approach means:
- Good quality pages → direct OCR (fast, free)
- Degraded pages → enhance first, then OCR (still free)
- Low confidence results → LLM verification (free with Ollama, paid with OpenAI/Anthropic)
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from config import PipelineConfig
from src.parser import extract_pages, extract_pages_lazy, PageImage
from src.quality import assess_quality, QualityReport
from src.enhancer import enhance_image
from src.ocr_engine import PaddleOCREngine, OCRResult
from src.llm_verifier import LLMVerifier
from src.exporter import PageResult, export_markdown, export_json, export_docx, export_xlsx

logger = logging.getLogger(__name__)


@dataclass
class ProcessingStats:
    """Statistics from a pipeline run."""
    total_pages: int = 0
    direct_ocr_pages: int = 0      # Tier 1: good quality, direct OCR
    enhanced_pages: int = 0         # Tier 2: needed OpenCV enhancement
    llm_verified_pages: int = 0     # Tier 3: needed LLM verification
    total_time_seconds: float = 0.0
    avg_confidence: float = 0.0


class DocuMindPipeline:
    """
    Main document processing pipeline.

    Usage:
        pipeline = DocuMindPipeline()
        results, stats = pipeline.process("document.pdf")
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig.from_env()
        self._ocr_engine = PaddleOCREngine(
            device=self.config.ocr.device,
            use_flash_attn=self.config.ocr.use_flash_attn,
        )
        self._llm_verifier = LLMVerifier(
            provider=self.config.llm.provider,
            model=self.config.llm.model,
            ollama_host=self.config.llm.ollama_host,
            openai_api_key=self.config.llm.openai_api_key,
            anthropic_api_key=self.config.llm.anthropic_api_key,
            max_tokens=self.config.llm.max_tokens,
            temperature=self.config.llm.temperature,
        )

    def process(
        self,
        input_path: str | Path,
        output_dir: str | Path | None = None,
        output_format: str = "markdown",
    ) -> tuple[list[PageResult], ProcessingStats]:
        """
        Process a PDF or directory of PDFs.

        Args:
            input_path: Path to a PDF file or directory of PDFs.
            output_dir: Where to save results. Defaults to config.
            output_format: "markdown", "json", "docx", "xlsx", or "all".

        Returns:
            Tuple of (list of PageResults, ProcessingStats).
        """
        input_path = Path(input_path)
        output_dir = Path(output_dir or self.config.exporter.output_dir)

        start_time = time.time()

        if input_path.is_dir():
            all_results = []
            all_stats = ProcessingStats()
            for pdf_file in sorted(input_path.glob("*.pdf")) + sorted(input_path.glob("*.PDF")):
                results, stats = self._process_single_pdf(pdf_file)
                all_results.extend(results)
                all_stats.total_pages += stats.total_pages
                all_stats.direct_ocr_pages += stats.direct_ocr_pages
                all_stats.enhanced_pages += stats.enhanced_pages
                all_stats.llm_verified_pages += stats.llm_verified_pages
            all_stats.total_time_seconds = time.time() - start_time
            if all_results:
                all_stats.avg_confidence = sum(r.confidence for r in all_results) / len(all_results)
                self._export(all_results, output_dir, output_format)
            return all_results, all_stats
        else:
            results, stats = self._process_single_pdf(input_path)
            stats.total_time_seconds = time.time() - start_time
            if results:
                self._export(results, output_dir, output_format)
            return results, stats

    def _process_single_pdf(self, pdf_path: Path) -> tuple[list[PageResult], ProcessingStats]:
        """Process a single PDF file through the tiered pipeline."""
        logger.info(f"Processing: {pdf_path.name}")
        stats = ProcessingStats()

        # Step 1: Extract pages
        pages = extract_pages(str(pdf_path), zoom=self.config.enhancer.zoom_factor)
        stats.total_pages = len(pages)

        results = []
        for page in pages:
            result = self._process_page(page, stats)
            results.append(result)

        if results:
            stats.avg_confidence = sum(r.confidence for r in results) / len(results)

        logger.info(
            f"Finished {pdf_path.name}: {stats.total_pages} pages, "
            f"{stats.enhanced_pages} enhanced, {stats.llm_verified_pages} LLM verified, "
            f"avg confidence={stats.avg_confidence:.3f}"
        )

        return results, stats

    def _process_page(self, page: PageImage, stats: ProcessingStats) -> PageResult:
        """Process a single page through the tiered pipeline."""
        was_enhanced = False
        was_llm_verified = False
        image = page.image

        # ── Tier 2 Check: Does this page need enhancement? ──
        if self.config.enable_enhancement:
            quality = assess_quality(
                image,
                blur_threshold=self.config.enhancer.blur_threshold,
                contrast_threshold=self.config.enhancer.contrast_threshold,
            )

            if quality.needs_enhancement:
                logger.info(f"Page {page.page_number}: Enhancing ({', '.join(quality.reasons)})")
                image = enhance_image(
                    image,
                    block_size=self.config.enhancer.adaptive_thresh_block_size,
                    constant=self.config.enhancer.adaptive_thresh_constant,
                    deskew=True,
                    skew_angle=quality.skew_angle,
                )
                was_enhanced = True
                stats.enhanced_pages += 1
            else:
                stats.direct_ocr_pages += 1

        # ── Tier 1: PaddleOCR-VL extraction ──
        ocr_result = self._ocr_engine.extract(image)

        # ── Tier 3 Check: Is confidence too low? ──
        if (
            self.config.enable_llm_verification
            and ocr_result.confidence < self.config.ocr.confidence_threshold
        ):
            logger.info(
                f"Page {page.page_number}: Low confidence ({ocr_result.confidence:.3f}), "
                f"triggering LLM verification"
            )
            try:
                verification = self._llm_verifier.verify(page.image, ocr_result.text)
                if verification.was_modified:
                    ocr_result.text = verification.corrected_text
                    ocr_result.markdown = verification.corrected_text
                    ocr_result.confidence = min(ocr_result.confidence + 0.2, 1.0)
                was_llm_verified = True
                stats.llm_verified_pages += 1
            except Exception as e:
                logger.error(f"LLM verification failed for page {page.page_number}: {e}")

        return PageResult(
            page_number=page.page_number,
            text=ocr_result.text,
            markdown=ocr_result.markdown,
            tables=ocr_result.tables,
            confidence=ocr_result.confidence,
            was_enhanced=was_enhanced,
            was_llm_verified=was_llm_verified,
            source_pdf=page.source_pdf,
        )

    def _export(self, results: list[PageResult], output_dir: Path, output_format: str):
        """Export results in the specified format."""
        if output_format in ("markdown", "all"):
            export_markdown(results, output_dir)
        if output_format in ("json", "all"):
            export_json(results, output_dir)
        if output_format in ("docx", "all"):
            try:
                export_docx(results, output_dir)
            except ImportError:
                logger.warning("python-docx not installed, skipping DOCX export")
        if output_format in ("xlsx", "all"):
            try:
                export_xlsx(results, output_dir)
            except ImportError:
                logger.warning("openpyxl not installed, skipping XLSX export")
