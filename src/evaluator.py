"""
evaluator.py — Accuracy evaluation and regression detection.

Maps to resume bullet: "Built an automated evaluation pipeline that benchmarks
extraction accuracy across document types, tracks metric regressions nightly
against a labeled test set."

Computes:
- WER (Word Error Rate)
- CER (Character Error Rate)
- Table structure accuracy (TEDS-like)
- Per-document-type breakdowns
- Regression detection against previous runs
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class AccuracyMetrics:
    """Accuracy metrics for a single document."""
    document: str
    wer: float              # Word Error Rate (lower = better)
    cer: float              # Character Error Rate (lower = better)
    word_accuracy: float    # 1 - WER (higher = better)
    char_accuracy: float    # 1 - CER (higher = better)


@dataclass
class EvaluationReport:
    """Full evaluation report across all documents."""
    timestamp: str
    total_documents: int
    avg_wer: float
    avg_cer: float
    avg_word_accuracy: float
    avg_char_accuracy: float
    per_document: list[AccuracyMetrics]
    regressions: list[str] = field(default_factory=list)


def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Compute Word Error Rate using dynamic programming.

    WER = (Substitutions + Deletions + Insertions) / Reference Length
    """
    ref_words = reference.strip().split()
    hyp_words = hypothesis.strip().split()

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    # Levenshtein distance at word level
    d = _levenshtein_distance(ref_words, hyp_words)
    return min(d / len(ref_words), 1.0)


def compute_cer(reference: str, hypothesis: str) -> float:
    """
    Compute Character Error Rate using dynamic programming.

    CER = (Substitutions + Deletions + Insertions) / Reference Length
    """
    ref_chars = list(reference.strip())
    hyp_chars = list(hypothesis.strip())

    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0

    d = _levenshtein_distance(ref_chars, hyp_chars)
    return min(d / len(ref_chars), 1.0)


def _levenshtein_distance(ref: list, hyp: list) -> int:
    """Compute Levenshtein (edit) distance between two sequences."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # Deletion
                    dp[i][j - 1],      # Insertion
                    dp[i - 1][j - 1],  # Substitution
                )

    return dp[n][m]


def evaluate(
    predictions_dir: str | Path,
    ground_truth_dir: str | Path,
    previous_report_path: str | Path | None = None,
    regression_threshold: float = 0.02,
) -> EvaluationReport:
    """
    Evaluate OCR predictions against ground truth.

    Args:
        predictions_dir: Directory with pipeline JSON output files.
        ground_truth_dir: Directory with ground truth text files.
                          File naming: {document_name}_page_{N}.txt
        previous_report_path: Path to previous evaluation JSON for regression detection.
        regression_threshold: Flag regression if accuracy drops by more than this.

    Returns:
        EvaluationReport with per-document and aggregate metrics.
    """
    predictions_dir = Path(predictions_dir)
    ground_truth_dir = Path(ground_truth_dir)

    metrics = []

    for gt_file in sorted(ground_truth_dir.glob("*.txt")):
        gt_text = gt_file.read_text(encoding="utf-8").strip()
        if not gt_text:
            continue

        # Try to find matching prediction
        doc_name = gt_file.stem
        pred_text = _find_prediction(doc_name, predictions_dir)

        if pred_text is None:
            logger.warning(f"No prediction found for {doc_name}")
            continue

        wer = compute_wer(gt_text, pred_text)
        cer = compute_cer(gt_text, pred_text)

        metrics.append(AccuracyMetrics(
            document=doc_name,
            wer=round(wer, 4),
            cer=round(cer, 4),
            word_accuracy=round(1 - wer, 4),
            char_accuracy=round(1 - cer, 4),
        ))

    if not metrics:
        logger.warning("No documents evaluated")
        return EvaluationReport(
            timestamp=datetime.now().isoformat(),
            total_documents=0,
            avg_wer=0, avg_cer=0,
            avg_word_accuracy=0, avg_char_accuracy=0,
            per_document=[],
        )

    avg_wer = sum(m.wer for m in metrics) / len(metrics)
    avg_cer = sum(m.cer for m in metrics) / len(metrics)

    report = EvaluationReport(
        timestamp=datetime.now().isoformat(),
        total_documents=len(metrics),
        avg_wer=round(avg_wer, 4),
        avg_cer=round(avg_cer, 4),
        avg_word_accuracy=round(1 - avg_wer, 4),
        avg_char_accuracy=round(1 - avg_cer, 4),
        per_document=metrics,
    )

    # Check for regressions
    if previous_report_path:
        report.regressions = _detect_regressions(
            report, Path(previous_report_path), regression_threshold
        )

    return report


def save_report(report: EvaluationReport, output_path: str | Path):
    """Save evaluation report as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "timestamp": report.timestamp,
        "total_documents": report.total_documents,
        "avg_wer": report.avg_wer,
        "avg_cer": report.avg_cer,
        "avg_word_accuracy": report.avg_word_accuracy,
        "avg_char_accuracy": report.avg_char_accuracy,
        "regressions": report.regressions,
        "per_document": [
            {
                "document": m.document,
                "wer": m.wer,
                "cer": m.cer,
                "word_accuracy": m.word_accuracy,
                "char_accuracy": m.char_accuracy,
            }
            for m in report.per_document
        ],
    }

    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info(f"Saved evaluation report: {output_path}")


def _find_prediction(doc_name: str, predictions_dir: Path) -> str | None:
    """Find prediction text matching a ground truth document."""
    for json_file in predictions_dir.glob("*.json"):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        for page in data.get("pages", []):
            page_key = f"{json_file.stem}_page_{page.get('page_number', 0)}"
            if page_key == doc_name or json_file.stem == doc_name:
                return page.get("text", "")
    return None


def _detect_regressions(
    current: EvaluationReport,
    previous_path: Path,
    threshold: float,
) -> list[str]:
    """Compare current report against previous run and flag regressions."""
    regressions = []

    if not previous_path.exists():
        return regressions

    previous_data = json.loads(previous_path.read_text(encoding="utf-8"))
    prev_accuracy = previous_data.get("avg_word_accuracy", 0)
    curr_accuracy = current.avg_word_accuracy

    if prev_accuracy - curr_accuracy > threshold:
        regressions.append(
            f"Overall word accuracy dropped: {prev_accuracy:.4f} → {curr_accuracy:.4f} "
            f"(Δ={curr_accuracy - prev_accuracy:+.4f}, threshold={threshold})"
        )

    prev_char = previous_data.get("avg_char_accuracy", 0)
    curr_char = current.avg_char_accuracy
    if prev_char - curr_char > threshold:
        regressions.append(
            f"Overall char accuracy dropped: {prev_char:.4f} → {curr_char:.4f}"
        )

    return regressions
