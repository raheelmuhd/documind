"""
cli.py — Command-line interface for DocuMind.

Usage:
    python cli.py process --input document.pdf --output ./results/
    python cli.py search --query "H2S" --index ./results/
    python cli.py evaluate --predictions ./results/ --ground-truth ./eval_data/
"""

import logging
import sys

import click

from config import PipelineConfig


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


@click.group()
def cli():
    """DocuMind — Intelligent Document Digitization Pipeline."""
    pass


@cli.command()
@click.option("--input", "-i", "input_path", required=True, help="PDF file or directory of PDFs")
@click.option("--output", "-o", "output_dir", default="./output/", help="Output directory")
@click.option("--format", "-f", "output_format", default="all",
              type=click.Choice(["markdown", "json", "docx", "xlsx", "all"]),
              help="Output format")
@click.option("--device", default="gpu", type=click.Choice(["gpu", "cpu"]), help="Processing device")
@click.option("--no-enhance", is_flag=True, help="Skip image enhancement (Tier 2)")
@click.option("--no-llm", is_flag=True, help="Skip LLM verification (Tier 3)")
def process(input_path, output_dir, output_format, device, no_enhance, no_llm):
    """Process PDF documents through the tiered OCR pipeline."""
    from src.pipeline import DocuMindPipeline

    config = PipelineConfig.from_env()
    config.ocr.device = device
    config.enable_enhancement = not no_enhance
    config.enable_llm_verification = not no_llm

    pipeline = DocuMindPipeline(config)
    results, stats = pipeline.process(input_path, output_dir, output_format)

    click.echo(f"\nProcessing Complete")
    click.echo(f"  Total pages:      {stats.total_pages}")
    click.echo(f"  Direct OCR:       {stats.direct_ocr_pages}")
    click.echo(f"  Enhanced (Tier 2): {stats.enhanced_pages}")
    click.echo(f"  LLM Verified (T3): {stats.llm_verified_pages}")
    click.echo(f"  Avg confidence:   {stats.avg_confidence:.3f}")
    click.echo(f"  Time:             {stats.total_time_seconds:.1f}s")
    click.echo(f"  Output:           {output_dir}")


@cli.command()
@click.option("--query", "-q", required=True, help="Search query")
@click.option("--index", "-i", "index_dir", default="./output/", help="Directory with processed results")
@click.option("--top-k", "-k", default=10, help="Number of results")
@click.option("--mode", default="hybrid", type=click.Choice(["keyword", "semantic", "hybrid"]))
def search(query, index_dir, top_k, mode):
    """Search across processed documents."""
    from src.search import DocumentSearchEngine

    engine = DocumentSearchEngine()
    engine.index_documents(index_dir)
    results = engine.search(query, top_k=top_k, mode=mode)

    if not results:
        click.echo("No results found.")
        return

    for i, r in enumerate(results, 1):
        click.echo(f"\n[{i}] {r.document} — Page {r.page_number} (score: {r.score:.3f}, {r.match_type})")
        click.echo(f"    {r.text_snippet}")


@cli.command()
@click.option("--predictions", "-p", required=True, help="Directory with pipeline output")
@click.option("--ground-truth", "-g", required=True, help="Directory with ground truth text files")
@click.option("--output", "-o", default="./eval_report.json", help="Output report path")
@click.option("--previous", default=None, help="Previous report for regression detection")
def evaluate(predictions, ground_truth, output, previous):
    """Evaluate OCR accuracy against ground truth."""
    from src.evaluator import evaluate as run_eval, save_report

    report = run_eval(predictions, ground_truth, previous)
    save_report(report, output)

    click.echo(f"\nEvaluation Report")
    click.echo(f"  Documents:        {report.total_documents}")
    click.echo(f"  Avg Word Accuracy: {report.avg_word_accuracy:.4f} ({report.avg_word_accuracy*100:.1f}%)")
    click.echo(f"  Avg Char Accuracy: {report.avg_char_accuracy:.4f} ({report.avg_char_accuracy*100:.1f}%)")
    click.echo(f"  Avg WER:          {report.avg_wer:.4f}")
    click.echo(f"  Avg CER:          {report.avg_cer:.4f}")

    if report.regressions:
        click.echo(f"\n  REGRESSIONS DETECTED:")
        for r in report.regressions:
            click.echo(f"    {r}")

    click.echo(f"\n  Report saved: {output}")


if __name__ == "__main__":
    cli()
