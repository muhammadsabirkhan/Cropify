"""
Streamlit Page — Crop Advisor (Module 1)

File: app/pages/crop_page.py

This page:
  - Shows 7 sliders for soil + weather inputs
  - Predicts top 3 crop recommendations with confidence
  - Displays styled result cards

How to run the full app:
  streamlit run app/main.py
"""

import streamlit as st
import joblib
import numpy as np

# ── Model file paths (change here only if paths change) ──────────────────────
MODEL_PATH   = 'models/crop_model.pkl'
SCALER_PATH  = 'models/crop_scaler.pkl'
ENCODER_PATH = 'models/label_encoder.pkl'

# ── Crop emoji mapping for visual output ─────────────────────────────────────
CROP_EMOJI = {
    'rice': '🌾', 'maize': '🌽', 'jute': '🌿', 'cotton': '🤍',
    'coconut': '🥥', 'papaya': '🍈', 'orange': '🍊', 'apple': '🍎',
    'muskmelon': '🍈', 'watermelon': '🍉', 'grapes': '🍇', 'mango': '🥭',
    'banana': '🍌', 'pomegranate': '🍎', 'lentil': '🫘', 'blackgram': '🫘',
    'mungbean': '🫘', 'mothbeans': '🫘', 'pigeonpeas': '🫘', 'kidneybeans': '🫘',
    'chickpea': '🫘', 'coffee': '☕',
}


@st.cache_resource          # Loads model files ONCE per session
def load_model():
    """
    Loads the 3 serialized files needed for prediction.
    @st.cache_resource ensures this runs only once even if user interacts
    with sliders repeatedly — critical for performance.
    """
    try:
        model   = joblib.load(MODEL_PATH)
        scaler  = joblib.load(SCALER_PATH)
        encoder = joblib.load(ENCODER_PATH)
        return model, scaler, encoder
    except FileNotFoundError as e:
        st.error(
            f"⚠️ Model files not found.\n\n"
            f"Please run `python modules/crop/train.py` first to generate the model files.\n\n"
            f"Error: {e}"
        )
        st.stop()


def run():
    """Main function called by app/main.py"""

    st.title("🌾 Crop Advisor")
    st.markdown(
        "Enter your **soil nutrients** and **weather conditions** to get "
        "personalized crop recommendations powered by Machine Learning."
    )
    st.markdown("---")

    model, scaler, encoder = load_model()

    # ── Input layout: two columns ─────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🌱 Soil Nutrients")
        st.caption("Values in mg/kg (milligrams per kilogram of soil)")

        N  = st.slider('Nitrogen (N)',   min_value=0,   max_value=140, value=70,
                       help='Available nitrogen in soil')
        P  = st.slider('Phosphorus (P)', min_value=5,   max_value=145, value=75,
                       help='Available phosphorus in soil')
        K  = st.slider('Potassium (K)',  min_value=5,   max_value=205, value=105,
                       help='Available potassium in soil')
        ph = st.slider('pH Level',       min_value=3.5, max_value=10.0, value=6.5,
                       step=0.1,
                       help='Soil pH: 6.0-7.0 is neutral, ideal for most crops')

    with col2:
        st.subheader("☁️ Weather Conditions")
        st.caption("Based on your region's average growing season data")

        temp     = st.slider('Temperature (°C)', min_value=8.0,   max_value=44.0,
                              value=25.0, step=0.5)
        humidity = st.slider('Humidity (%)',      min_value=14.0,  max_value=100.0,
                              value=70.0, step=0.5)
        rainfall = st.slider('Rainfall (mm)',     min_value=20.0,  max_value=300.0,
                              value=100.0, step=1.0)

    # ── Input validation ──────────────────────────────────────────────────────
    errors = []
    if ph < 0 or ph > 14:
        errors.append("pH must be between 0 and 14")
    if temp < -20 or temp > 60:
        errors.append("Temperature seems unrealistic")
    if humidity < 0 or humidity > 100:
        errors.append("Humidity must be between 0% and 100%")

    if errors:
        for e in errors:
            st.error(f"❌ {e}")
        return

    # ── Show current input summary ────────────────────────────────────────────
    with st.expander("📊 View current input values", expanded=False):
        cols = st.columns(4)
        cols[0].metric("N", f"{N} mg/kg")
        cols[1].metric("P", f"{P} mg/kg")
        cols[2].metric("K", f"{K} mg/kg")
        cols[3].metric("pH", f"{ph}")
        cols2 = st.columns(3)
        cols2[0].metric("Temp", f"{temp}°C")
        cols2[1].metric("Humidity", f"{humidity}%")
        cols2[2].metric("Rainfall", f"{rainfall}mm")

    st.markdown("")

    # ── Predict button ────────────────────────────────────────────────────────
    if st.button("🔍 Get Crop Recommendation", type="primary",
                 use_container_width=True):

        with st.spinner("Analyzing conditions and consulting model..."):

            # Prepare input: shape (1, 7) for scaler
            raw_input = np.array([[N, P, K, temp, humidity, ph, rainfall]])
            scaled    = scaler.transform(raw_input)

            # Get probability scores for all 22 classes
            probas    = model.predict_proba(scaled)[0]
            top3_idx  = np.argsort(probas)[::-1][:3]
            top3_crops = encoder.classes_[top3_idx]
            top3_conf  = probas[top3_idx] * 100

        st.success(
            f"**Best recommendation:** "
            f"{CROP_EMOJI.get(top3_crops[0], '🌱')} **{top3_crops[0].title()}** "
            f"({top3_conf[0]:.1f}% confidence)"
        )

        st.subheader("Top 3 Recommended Crops")
        st.caption("Based on your soil and weather conditions")

        for rank, (crop, conf) in enumerate(zip(top3_crops, top3_conf), 1):
            emoji = CROP_EMOJI.get(crop, '🌱')
            with st.container():
                c1, c2, c3 = st.columns([0.5, 3, 6])
                c1.markdown(f"**#{rank}**")
                c2.markdown(f"{emoji} **{crop.title()}**")
                c3.progress(int(conf), text=f"{conf:.1f}%")

        st.markdown("---")
        st.caption(
            "📌 This recommendation is based on statistical patterns in agricultural data. "
            "Always consult local agronomists before planting decisions."
        )