"""Tests for the evaluator module."""

import pytest
from src.evaluator import compute_wer, compute_cer, _levenshtein_distance


class TestWER:
    def test_identical_strings(self):
        assert compute_wer("hello world", "hello world") == 0.0

    def test_completely_different(self):
        assert compute_wer("hello world", "foo bar") == 1.0

    def test_one_substitution(self):
        # 1 error out of 3 words
        wer = compute_wer("the quick fox", "the slow fox")
        assert abs(wer - 1 / 3) < 0.01

    def test_insertion(self):
        wer = compute_wer("hello world", "hello beautiful world")
        assert abs(wer - 1 / 2) < 0.01

    def test_deletion(self):
        wer = compute_wer("the quick brown fox", "the brown fox")
        assert abs(wer - 1 / 4) < 0.01

    def test_empty_reference(self):
        assert compute_wer("", "") == 0.0
        assert compute_wer("", "hello") == 1.0

    def test_empty_hypothesis(self):
        assert compute_wer("hello world", "") == 1.0


class TestCER:
    def test_identical_strings(self):
        assert compute_cer("hello", "hello") == 0.0

    def test_one_char_error(self):
        cer = compute_cer("hello", "hallo")
        assert abs(cer - 1 / 5) < 0.01

    def test_empty_strings(self):
        assert compute_cer("", "") == 0.0

    def test_completely_different(self):
        cer = compute_cer("abc", "xyz")
        assert cer == 1.0


class TestLevenshtein:
    def test_identical(self):
        assert _levenshtein_distance(list("abc"), list("abc")) == 0

    def test_insertion(self):
        assert _levenshtein_distance(list("ac"), list("abc")) == 1

    def test_deletion(self):
        assert _levenshtein_distance(list("abc"), list("ac")) == 1

    def test_substitution(self):
        assert _levenshtein_distance(list("abc"), list("axc")) == 1

    def test_empty(self):
        assert _levenshtein_distance([], list("abc")) == 3
        assert _levenshtein_distance(list("abc"), []) == 3
