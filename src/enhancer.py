"""
enhancer.py — Image enhancement for degraded scans (Tier 2).

This module contains the OpenCV preprocessing pipeline adapted from the
original production notebook. It handles:
- Adaptive thresholding to clean noisy backgrounds
- Deskewing rotated pages
- Contrast enhancement for faded text
- Resolution upscaling for small/low-DPI scans

This code is your original engineering — the adaptive thresholding parameters
(block_size=27, C=20) were tuned on real oilfield documents from Libya.
PaddleOCR-VL handles most documents without this, but badly degraded scans
still benefit from preprocessing.
"""

import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def enhance_image(
    image: np.ndarray,
    block_size: int = 27,
    constant: int = 20,
    deskew: bool = True,
    skew_angle: float = 0.0,
    upscale_factor: float = 1.0,
) -> np.ndarray:
    """
    Full enhancement pipeline for a degraded scan.

    Args:
        image: HxWxC numpy array (RGB).
        block_size: Adaptive threshold neighborhood size. Must be odd.
                    Larger = more tolerant of uneven lighting.
        constant: Adaptive threshold constant subtracted from mean.
                  Higher = more aggressive background removal.
        deskew: Whether to correct page rotation.
        skew_angle: Pre-detected skew angle from quality assessment.
        upscale_factor: Factor to upscale image before processing.
                        Use >1.0 for very small/low-DPI scans.

    Returns:
        Enhanced image as HxWxC numpy array (RGB).
    """
    logger.info(f"Enhancing image: block_size={block_size}, C={constant}, deskew={deskew}")

    result = image.copy()

    # Step 1: Upscale if needed (for low-DPI scans)
    if upscale_factor > 1.0:
        result = _upscale(result, upscale_factor)

    # Step 2: Deskew if rotated
    if deskew and abs(skew_angle) > 0.5:
        result = _deskew(result, skew_angle)

    # Step 3: Convert to grayscale
    gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)

    # Step 4: Adaptive thresholding
    # This is the core enhancement from the original notebook.
    # ADAPTIVE_THRESH_MEAN_C works better than GAUSSIAN for scanned documents
    # because the lighting is usually uneven from the scanner bed.
    cleaned = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block_size,
        constant,
    )

    # Step 5: Convert back to RGB (PaddleOCR-VL expects RGB input)
    result = cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)

    logger.info("Enhancement complete")
    return result


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """
    CLAHE-based contrast enhancement for faded text.

    Uses Contrast Limited Adaptive Histogram Equalization.
    Less aggressive than full adaptive thresholding — useful when
    the document is readable but faded.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def _upscale(image: np.ndarray, factor: float) -> np.ndarray:
    """Upscale image by a given factor using Lanczos interpolation."""
    h, w = image.shape[:2]
    new_w = int(w * factor)
    new_h = int(h * factor)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)


def _deskew(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate image to correct skew.

    Args:
        image: Input image.
        angle: Skew angle in degrees (from quality assessment).

    Returns:
        Deskewed image.
    """
    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    # Rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Calculate new bounding box to avoid cropping
    cos = np.abs(rotation_matrix[0, 0])
    sin = np.abs(rotation_matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    rotation_matrix[0, 2] += (new_w - w) / 2
    rotation_matrix[1, 2] += (new_h - h) / 2

    rotated = cv2.warpAffine(
        image, rotation_matrix, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),  # White background
    )

    logger.debug(f"Deskewed by {angle:.1f}°")
    return rotated
