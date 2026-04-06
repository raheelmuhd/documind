"""
config.py — Central configuration for DocuMind pipeline.

All settings are loaded from environment variables or a .env file.
No API keys are required for the default (fully local) configuration.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

# Load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass
class OCRConfig:
    """Settings for the PaddleOCR-VL engine."""
    device: str = os.getenv("OCR_DEVICE", "gpu")
    confidence_threshold: float = float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.7"))
    max_image_size: int = int(os.getenv("OCR_MAX_IMAGE_SIZE", "2048"))
    use_flash_attn: bool = os.getenv("OCR_USE_FLASH_ATTN", "true").lower() == "true"


@dataclass
class EnhancerConfig:
    """Settings for OpenCV image enhancement (Tier 2)."""
    zoom_factor: float = float(os.getenv("ENHANCE_ZOOM", "3.5"))
    adaptive_thresh_block_size: int = int(os.getenv("ENHANCE_BLOCK_SIZE", "27"))
    adaptive_thresh_constant: int = int(os.getenv("ENHANCE_CONSTANT", "20"))
    blur_threshold: float = float(os.getenv("BLUR_THRESHOLD", "100.0"))
    contrast_threshold: float = float(os.getenv("CONTRAST_THRESHOLD", "50.0"))


@dataclass
class LLMConfig:
    """Settings for the LLM verification tier (Tier 3)."""
    provider: str = os.getenv("LLM_PROVIDER", "ollama")  # ollama, openai, anthropic
    model: str = os.getenv("LLM_MODEL", "qwen3:8b")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "2000"))
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))


@dataclass
class SearchConfig:
    """Settings for semantic search / FAISS indexing."""
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    faiss_index_path: str = os.getenv("FAISS_INDEX_PATH", "./index/")
    chunk_size: int = int(os.getenv("SEARCH_CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("SEARCH_CHUNK_OVERLAP", "64"))


@dataclass
class ExporterConfig:
    """Settings for output export."""
    output_format: str = os.getenv("OUTPUT_FORMAT", "markdown")  # markdown, json, docx, xlsx
    output_dir: str = os.getenv("OUTPUT_DIR", "./output/")


@dataclass
class EvaluatorConfig:
    """Settings for accuracy evaluation."""
    ground_truth_dir: str = os.getenv("GROUND_TRUTH_DIR", "./eval_data/")
    regression_threshold: float = float(os.getenv("REGRESSION_THRESHOLD", "0.02"))


@dataclass
class PipelineConfig:
    """Master configuration that bundles all sub-configs."""
    ocr: OCRConfig = field(default_factory=OCRConfig)
    enhancer: EnhancerConfig = field(default_factory=EnhancerConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    exporter: ExporterConfig = field(default_factory=ExporterConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)

    # Pipeline behavior
    enable_enhancement: bool = os.getenv("ENABLE_ENHANCEMENT", "true").lower() == "true"
    enable_llm_verification: bool = os.getenv("ENABLE_LLM_VERIFICATION", "true").lower() == "true"
    enable_search_indexing: bool = os.getenv("ENABLE_SEARCH_INDEXING", "true").lower() == "true"

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Create config from environment variables."""
        return cls()


# Singleton config instance
config = PipelineConfig.from_env()
