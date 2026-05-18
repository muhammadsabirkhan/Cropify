"""Streamlit page for Module 4: Plant disease detection."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from modules.disease.predict import (
    get_treatment_guidance,
    load_disease_assets,
    predict_disease_from_bytes,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "disease_model.h5"


@st.cache_resource(show_spinner=False)
def load_cached_assets():
    """Load the disease model once for the entire Streamlit session."""

    return load_disease_assets(MODEL_PATH)


def run() -> None:
    """Render the disease detection page."""

    st.title("🍃 Disease Detector")
    st.markdown(
        "Upload a leaf image from the PlantVillage classes to identify the most likely disease and get a quick treatment summary."
    )
    st.markdown("---")

    try:
        model, class_names = load_cached_assets()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"],
        help="Clear, close-up leaf images work best.",
    )

    if uploaded_file is None:
        st.info("Upload a plant leaf image to run the disease classifier.")
        return

    image_bytes = uploaded_file.getvalue()
    preview_image = Image.open(BytesIO(image_bytes)).convert("RGB")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(preview_image, caption="Uploaded image", use_container_width=True)
    with col2:
        st.subheader("Image Checks")
        st.metric("Width", preview_image.width)
        st.metric("Height", preview_image.height)
        st.metric("Mode", preview_image.mode)
        st.caption("The model expects RGB images resized to 128 × 128 pixels.")

    if st.button("Predict disease", type="primary", use_container_width=True):
        if preview_image.width < 32 or preview_image.height < 32:
            st.error("The uploaded image is too small to analyze reliably.")
            st.stop()

        with st.spinner("Running disease classification..."):
            prediction = predict_disease_from_bytes(model, class_names, image_bytes)

        disease_name = str(prediction["predicted_class"])
        confidence = float(prediction["confidence"])
        top_predictions = prediction["top_predictions"]

        st.success(f"Predicted disease: {disease_name} ({confidence:.2f}% confidence)")

        st.subheader("Treatment Guidance")
        st.info(get_treatment_guidance(disease_name))

        st.subheader("Top Predictions")
        for item in top_predictions:
            st.write(f"- {item['class_name']}: {item['confidence']:.2f}%")

        st.caption(
            "This result is a decision-support signal, not a substitute for field inspection or local agronomic advice."
        )
