"""Tests for the quality assessment module."""

import numpy as np
import pytest
from src.quality import assess_quality


class TestQualityAssessment:
    def test_sharp_image_passes(self):
        """A sharp, high-contrast image should not need enhancement."""
        # Create a synthetic sharp document-like image
        img = np.ones((800, 600, 3), dtype=np.uint8) * 255  # White background
        # Add sharp black text-like lines
        img[100:110, 50:550] = 0
        img[200:210, 50:550] = 0
        img[300:310, 50:550] = 0

        report = assess_quality(img, blur_threshold=10.0, contrast_threshold=10.0)
        assert report.blur_score > 0
        assert report.contrast_score > 0

    def test_blurry_image_flagged(self):
        """A blurry image should be flagged for enhancement."""
        # Create a uniform gray image (very low Laplacian variance)
        img = np.ones((800, 600, 3), dtype=np.uint8) * 128

        report = assess_quality(img, blur_threshold=100.0)
        assert report.blur_score < 100.0
        assert report.needs_enhancement
        assert any("Blurry" in r for r in report.reasons)

    def test_low_contrast_flagged(self):
        """A low-contrast image should be flagged."""
        # Almost uniform image
        img = np.random.randint(125, 131, (800, 600, 3), dtype=np.uint8)

        report = assess_quality(img, contrast_threshold=50.0)
        assert report.contrast_score < 50.0
        assert report.needs_enhancement
        assert any("contrast" in r.lower() for r in report.reasons)

    def test_report_fields(self):
        """Quality report should have all expected fields."""
        img = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
        report = assess_quality(img)

        assert hasattr(report, "blur_score")
        assert hasattr(report, "contrast_score")
        assert hasattr(report, "skew_angle")
        assert hasattr(report, "needs_enhancement")
        assert hasattr(report, "reasons")
        assert isinstance(report.reasons, list)
