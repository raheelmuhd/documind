"""
llm_verifier.py — LLM-based verification for low-confidence OCR results (Tier 3).

When PaddleOCR-VL's confidence is below the threshold, this module sends the
page image + OCR text to an LLM for verification and correction.

Supports three providers:
1. Ollama (free, local) — default, no API key needed
2. OpenAI (paid, cloud) — GPT-4o with vision
3. Anthropic (paid, cloud) — Claude with vision

The original notebook used GPT-4o for ALL pages. This tiered approach only
triggers the LLM for the ~5-10% of pages that need it, cutting costs by 90%+.
"""

import base64
import logging
from dataclasses import dataclass

import numpy as np
from PIL import Image
import io

logger = logging.getLogger(__name__)

VERIFICATION_PROMPT = """You are a document OCR verification assistant. I have a scanned document image
and the OCR engine's text extraction. Your job is to:

1. Compare the OCR text against the image
2. Fix any obvious errors (wrong characters, missing words, broken tables)
3. If there is a table, format it properly with aligned columns
4. Preserve the original document structure and layout
5. Only output the corrected text — no commentary, no explanations

OCR Text:
{ocr_text}

Please provide the corrected, properly formatted version of this document."""


@dataclass
class VerificationResult:
    """Result from LLM verification."""
    corrected_text: str
    provider: str
    model: str
    was_modified: bool  # True if LLM changed the text


class LLMVerifier:
    """
    Configurable LLM verification for low-confidence OCR results.

    Usage:
        verifier = LLMVerifier(provider="ollama", model="qwen3:8b")
        result = verifier.verify(image_array, ocr_text)
        print(result.corrected_text)
    """

    def __init__(
        self,
        provider: str = "ollama",
        model: str = "qwen3:8b",
        ollama_host: str = "http://localhost:11434",
        openai_api_key: str = "",
        anthropic_api_key: str = "",
        max_tokens: int = 2000,
        temperature: float = 0.1,
    ):
        self.provider = provider
        self.model = model
        self.ollama_host = ollama_host
        self.openai_api_key = openai_api_key
        self.anthropic_api_key = anthropic_api_key
        self.max_tokens = max_tokens
        self.temperature = temperature

    def verify(self, image: np.ndarray, ocr_text: str) -> VerificationResult:
        """
        Verify and correct OCR text using an LLM with vision.

        Args:
            image: Page image as numpy array (RGB).
            ocr_text: Text extracted by PaddleOCR-VL.

        Returns:
            VerificationResult with corrected text.
        """
        prompt = VERIFICATION_PROMPT.format(ocr_text=ocr_text)
        image_b64 = _encode_image(image)

        if self.provider == "ollama":
            corrected = self._verify_ollama(prompt, image_b64)
        elif self.provider == "openai":
            corrected = self._verify_openai(prompt, image_b64)
        elif self.provider == "anthropic":
            corrected = self._verify_anthropic(prompt, image_b64)
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

        was_modified = corrected.strip() != ocr_text.strip()

        return VerificationResult(
            corrected_text=corrected,
            provider=self.provider,
            model=self.model,
            was_modified=was_modified,
        )

    def _verify_ollama(self, prompt: str, image_b64: str) -> str:
        """Verify using Ollama (free, local)."""
        import requests

        response = requests.post(
            f"{self.ollama_host}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "images": [image_b64],
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json().get("response", "")

    def _verify_openai(self, prompt: str, image_b64: str) -> str:
        """Verify using OpenAI GPT-4o."""
        from openai import OpenAI

        client = OpenAI(api_key=self.openai_api_key)

        response = client.chat.completions.create(
            model=self.model if self.model != "qwen3:8b" else "gpt-4o",
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {
                    "role": "system",
                    "content": "You are a document OCR verification assistant that corrects text extraction errors.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_b64}"
                            },
                        },
                    ],
                },
            ],
        )

        return response.choices[0].message.content or ""

    def _verify_anthropic(self, prompt: str, image_b64: str) -> str:
        """Verify using Anthropic Claude."""
        import anthropic

        client = anthropic.Anthropic(api_key=self.anthropic_api_key)

        response = client.messages.create(
            model=self.model if "claude" in self.model else "claude-sonnet-4-20250514",
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
        )

        return response.content[0].text if response.content else ""


def _encode_image(image: np.ndarray) -> str:
    """Encode numpy image array to base64 JPEG string."""
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
