"""
exporter.py — Export OCR results to various formats.

Supports: Markdown, JSON, Word (docx), Excel (xlsx).
This maps to the resume bullet: "structure into clean Word and Excel formats."
"""

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class PageResult:
    """Final processed result for a single page."""
    page_number: int
    text: str
    markdown: str
    tables: list[str]
    confidence: float
    was_enhanced: bool
    was_llm_verified: bool
    source_pdf: str


def export_markdown(results: list[PageResult], output_dir: str | Path) -> Path:
    """Export results as a single Markdown file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_name = Path(results[0].source_pdf).stem if results else "output"
    output_path = output_dir / f"{source_name}.md"

    lines = [f"# {source_name}\n"]
    for r in results:
        lines.append(f"\n## Page {r.page_number}\n")
        lines.append(r.markdown or r.text)
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Exported Markdown: {output_path}")
    return output_path


def export_json(results: list[PageResult], output_dir: str | Path) -> Path:
    """Export results as structured JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_name = Path(results[0].source_pdf).stem if results else "output"
    output_path = output_dir / f"{source_name}.json"

    data = {
        "source": results[0].source_pdf if results else "",
        "total_pages": len(results),
        "pages": [asdict(r) for r in results],
        "metadata": {
            "enhanced_pages": sum(1 for r in results if r.was_enhanced),
            "llm_verified_pages": sum(1 for r in results if r.was_llm_verified),
            "avg_confidence": sum(r.confidence for r in results) / max(len(results), 1),
            "tables_found": sum(1 for r in results if r.tables),
        },
    }

    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Exported JSON: {output_path}")
    return output_path


def export_docx(results: list[PageResult], output_dir: str | Path) -> Path:
    """Export results as a Word document."""
    from docx import Document
    from docx.shared import Pt, Inches

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_name = Path(results[0].source_pdf).stem if results else "output"
    output_path = output_dir / f"{source_name}.docx"

    doc = Document()
    doc.add_heading(source_name, level=0)

    for r in results:
        doc.add_heading(f"Page {r.page_number}", level=1)
        doc.add_paragraph(r.text)

        # Add tables if present
        for table_md in r.tables:
            _add_markdown_table_to_docx(doc, table_md)

        doc.add_page_break()

    doc.save(str(output_path))
    logger.info(f"Exported DOCX: {output_path}")
    return output_path


def export_xlsx(results: list[PageResult], output_dir: str | Path) -> Path:
    """Export extracted tables to an Excel workbook."""
    import openpyxl

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_name = Path(results[0].source_pdf).stem if results else "output"
    output_path = output_dir / f"{source_name}_tables.xlsx"

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(["Page", "Confidence", "Enhanced", "LLM Verified", "Tables Found"])
    for r in results:
        ws.append([r.page_number, r.confidence, r.was_enhanced, r.was_llm_verified, len(r.tables)])

    # Each table gets its own sheet
    table_idx = 0
    for r in results:
        for table_md in r.tables:
            table_idx += 1
            sheet_name = f"P{r.page_number}_T{table_idx}"[:31]  # Excel sheet name limit
            ws_table = wb.create_sheet(title=sheet_name)
            _add_markdown_table_to_xlsx(ws_table, table_md)

    wb.save(str(output_path))
    logger.info(f"Exported XLSX: {output_path}")
    return output_path


def _add_markdown_table_to_docx(doc, table_md: str):
    """Parse markdown table and add to Word document."""
    rows = [r.strip() for r in table_md.strip().split("\n") if r.strip()]
    if len(rows) < 2:
        return

    # Parse cells
    parsed_rows = []
    for row in rows:
        cells = [c.strip() for c in row.split("|") if c.strip()]
        if cells and not all(c.replace("-", "").replace(":", "") == "" for c in cells):
            parsed_rows.append(cells)

    if not parsed_rows:
        return

    # Create table
    num_cols = max(len(r) for r in parsed_rows)
    table = doc.add_table(rows=len(parsed_rows), cols=num_cols)
    table.style = "Table Grid"

    for i, row_cells in enumerate(parsed_rows):
        for j, cell_text in enumerate(row_cells):
            if j < num_cols:
                table.cell(i, j).text = cell_text


def _add_markdown_table_to_xlsx(ws, table_md: str):
    """Parse markdown table and add to Excel worksheet."""
    rows = [r.strip() for r in table_md.strip().split("\n") if r.strip()]

    for row in rows:
        cells = [c.strip() for c in row.split("|") if c.strip()]
        if cells and not all(c.replace("-", "").replace(":", "") == "" for c in cells):
            ws.append(cells)
