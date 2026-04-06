"""
app.py — Streamlit frontend for DocuMind.

Upload a PDF → see the enhanced image, raw OCR, and cleaned output side by side.
Deploy free on Streamlit Cloud for live demos.

Run: streamlit run app.py
"""

import tempfile
from pathlib import Path

import streamlit as st
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="DocuMind — Document Digitization",
    page_icon="📄",
    layout="wide",
)

st.title("📄 DocuMind")
st.markdown("**Intelligent Document Digitization Pipeline** — Upload a scanned PDF and watch the tiered OCR pipeline in action.")

# Sidebar configuration
with st.sidebar:
    st.header("Pipeline Settings")
    device = st.selectbox("Device", ["cpu", "gpu"], index=0)
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.7, 0.05)
    enable_enhancement = st.checkbox("Enable Image Enhancement (Tier 2)", value=True)
    enable_llm = st.checkbox("Enable LLM Verification (Tier 3)", value=False)

    if enable_llm:
        llm_provider = st.selectbox("LLM Provider", ["ollama", "openai", "anthropic"])
        llm_model = st.text_input("Model", value="qwen3:8b" if llm_provider == "ollama" else "gpt-4o")
    else:
        llm_provider = "ollama"
        llm_model = "qwen3:8b"

# File upload
uploaded_file = st.file_uploader("Upload a PDF or image", type=["pdf", "png", "jpg", "jpeg"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as f:
        f.write(uploaded_file.read())
        temp_path = f.name

    try:
        from config import PipelineConfig
        from src.parser import extract_pages
        from src.quality import assess_quality
        from src.enhancer import enhance_image

        config = PipelineConfig.from_env()
        config.ocr.device = device
        config.ocr.confidence_threshold = confidence_threshold
        config.enable_enhancement = enable_enhancement
        config.enable_llm_verification = enable_llm
        config.llm.provider = llm_provider
        config.llm.model = llm_model

        # Extract pages
        with st.spinner("Extracting pages..."):
            if temp_path.endswith(".pdf"):
                pages = extract_pages(temp_path)
            else:
                img = np.array(Image.open(temp_path).convert("RGB"))
                from src.parser import PageImage
                pages = [PageImage(page_number=1, image=img, width=img.shape[1], height=img.shape[0], source_pdf=temp_path)]

        # Page selector
        page_num = st.selectbox("Select Page", range(1, len(pages) + 1))
        page = pages[page_num - 1]

        # Three-column layout
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Original")
            st.image(page.image, use_container_width=True)

        with col2:
            st.subheader("Quality Assessment")
            quality = assess_quality(page.image)
            st.metric("Blur Score", f"{quality.blur_score:.1f}", delta="OK" if quality.blur_score >= 100 else "Low")
            st.metric("Contrast", f"{quality.contrast_score:.1f}", delta="OK" if quality.contrast_score >= 50 else "Low")
            st.metric("Skew", f"{quality.skew_angle:.1f}°")
            st.metric("Needs Enhancement", "Yes" if quality.needs_enhancement else "No")

            if quality.needs_enhancement and enable_enhancement:
                enhanced = enhance_image(page.image, skew_angle=quality.skew_angle)
                st.subheader("Enhanced")
                st.image(enhanced, use_container_width=True)

        with col3:
            st.subheader("OCR Output")
            with st.spinner("Running PaddleOCR-VL..."):
                try:
                    from src.ocr_engine import PaddleOCREngine
                    engine = PaddleOCREngine(device=device)

                    process_image = page.image
                    if quality.needs_enhancement and enable_enhancement:
                        process_image = enhance_image(page.image, skew_angle=quality.skew_angle)

                    result = engine.extract(process_image)
                    st.metric("Confidence", f"{result.confidence:.3f}")
                    st.metric("Tables Found", len(result.tables))

                    st.text_area("Extracted Text", result.text, height=400)

                    if result.tables:
                        st.subheader("Extracted Tables")
                        for i, table in enumerate(result.tables):
                            st.markdown(f"**Table {i+1}:**")
                            st.markdown(table)
                except Exception as e:
                    st.error(f"OCR failed: {e}")
                    st.info("Make sure PaddleOCR-VL is installed: pip install paddleocr[doc-parser]")

    finally:
        Path(temp_path).unlink(missing_ok=True)
else:
    st.info("👆 Upload a scanned PDF or image to get started.")

    st.markdown("---")
    st.markdown("""
    ### How It Works

    **Tier 1 — PaddleOCR-VL** (SOTA, free, 94.5% accuracy)
    Direct OCR for good quality documents. Handles text, tables, formulas, 109 languages.

    **Tier 2 — OpenCV Enhancement** (free)
    Adaptive thresholding + deskewing for degraded scans. Parameters tuned on real oilfield documents.

    **Tier 3 — LLM Verification** (optional)
    For low-confidence pages, sends image + OCR text to an LLM for correction.
    Free with Ollama (local), or use OpenAI/Anthropic APIs.
    """)
