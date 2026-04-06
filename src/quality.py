"""
quality.py — Image quality assessment.

Determines whether a scanned page image is "good enough" for direct OCR
or needs enhancement first. This is the routing decision in the tiered pipeline.

Checks three things:
1. Blur (Laplacian variance) — is the text sharp enough to read?
2. Contrast (standard deviation of grayscale) — is there enough difference between text and background?
3. Skew (Hough line detection) — is the page rotated?

If quality is poor, the image gets routed through the OpenCV enhancer (Tier 2)
before being sent to PaddleOCR-VL.
"""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class QualityReport:
    """Assessment results for a single page image."""
    blur_score: float          # Higher = sharper. Below threshold = blurry.
    contrast_score: float      # Higher = more contrast. Below threshold = washed out.
    skew_angle: float          # Detected rotation in degrees.
    needs_enhancement: bool    # True if any metric is below threshold.
    reasons: list[str]         # Human-readable reasons for enhancement.


def assess_quality(
    image: np.ndarray,
    blur_threshold: float = 100.0,
    contrast_threshold: float = 50.0,
    skew_threshold: float = 2.0,
) -> QualityReport:
    """
    Assess image quality and decide if enhancement is needed.

    Args:
        image: HxWxC numpy array (RGB or BGR).
        blur_threshold: Laplacian variance below this = blurry.
        contrast_threshold: Grayscale std dev below this = low contrast.
        skew_threshold: Skew angle (degrees) above this = needs deskewing.

    Returns:
        QualityReport with scores and enhancement decision.
    """
    # Convert to grayscale for analysis
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image

    # 1. Blur detection via Laplacian variance
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    blur_score = float(laplacian.var())

    # 2. Contrast detection via grayscale standard deviation
    contrast_score = float(gray.std())

    # 3. Skew detection via Hough lines
    skew_angle = _detect_skew(gray)

    # Decision logic
    reasons = []
    if blur_score < blur_threshold:
        reasons.append(f"Blurry (score={blur_score:.1f}, threshold={blur_threshold})")
    if contrast_score < contrast_threshold:
        reasons.append(f"Low contrast (score={contrast_score:.1f}, threshold={contrast_threshold})")
    if abs(skew_angle) > skew_threshold:
        reasons.append(f"Skewed (angle={skew_angle:.1f}°, threshold=±{skew_threshold}°)")

    needs_enhancement = len(reasons) > 0

    if needs_enhancement:
        logger.info(f"Enhancement needed: {'; '.join(reasons)}")
    else:
        logger.debug(f"Quality OK: blur={blur_score:.1f}, contrast={contrast_score:.1f}, skew={skew_angle:.1f}°")

    return QualityReport(
        blur_score=blur_score,
        contrast_score=contrast_score,
        skew_angle=skew_angle,
        needs_enhancement=needs_enhancement,
        reasons=reasons,
    )


def _detect_skew(gray: np.ndarray) -> float:
    """
    Detect page skew angle using Hough line transform.

    Returns angle in degrees. Positive = clockwise rotation.
    """
    # Edge detection
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Hough line detection
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=100, minLineLength=100, maxLineGap=10
    )

    if lines is None or len(lines) == 0:
        return 0.0

    # Calculate angles of all detected lines
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 - x1 == 0:
            continue
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # Only consider near-horizontal lines (text lines)
        if abs(angle) < 45:
            angles.append(angle)

    if not angles:
        return 0.0

    # Return median angle (robust to outliers)
    return float(np.median(angles))
