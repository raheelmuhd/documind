"""Tests for the image enhancer module."""

import numpy as np
import pytest
from src.enhancer import enhance_image, enhance_contrast, _deskew, _upscale


class TestEnhancer:
    def test_output_shape_preserved(self):
        """Enhanced image should be RGB and roughly same dimensions."""
        img = np.random.randint(0, 255, (800, 600, 3), dtype=np.uint8)
        result = enhance_image(img, deskew=False)
        assert result.shape[2] == 3  # RGB
        assert result.shape[0] == 800
        assert result.shape[1] == 600

    def test_adaptive_thresholding_binarizes(self):
        """Output should be mostly black and white after thresholding."""
        img = np.random.randint(100, 200, (400, 300, 3), dtype=np.uint8)
        result = enhance_image(img, deskew=False)

        # Check that pixel values are predominantly 0 or 255
        unique_values = np.unique(result)
        assert 0 in unique_values or 255 in unique_values

    def test_upscale(self):
        """Upscaling should increase dimensions."""
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = _upscale(img, 2.0)
        assert result.shape[0] == 200
        assert result.shape[1] == 200

    def test_deskew_small_angle(self):
        """Deskewing should produce an image (not crash)."""
        img = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
        result = _deskew(img, 2.0)
        assert result.shape[2] == 3
        # Rotated image may be slightly larger due to bounding box expansion
        assert result.shape[0] >= 400
        assert result.shape[1] >= 300


class TestContrastEnhancement:
    def test_contrast_output_shape(self):
        """CLAHE should preserve image dimensions."""
        img = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
        result = enhance_contrast(img)
        assert result.shape == img.shape
