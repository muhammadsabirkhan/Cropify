"""
Streamlit Page — Fertilizer Advisor (Module 2)

File: app/pages/fertilizer_page.py

This page:
  - Dropdowns for Crop Type and Soil Type
  - Number inputs for N, P, K, Temperature, Humidity, Moisture
  - Predicts the recommended fertilizer
  - Shows NPK guidance card for the recommended fertilizer
"""

import streamlit as st
import joblib
import numpy as np

# ── Model paths ───────────────────────────────────────────────────────────────
MODEL_PATH      = 'models/fertilizer_model.pkl'
SCALER_PATH     = 'models/fertilizer_scaler.pkl'
SOIL_ENC_PATH   = 'models/fertilizer_soil_encoder.pkl'
CROP_ENC_PATH   = 'models/fertilizer_crop_encoder.pkl'
LABEL_ENC_PATH  = 'models/fertilizer_label_encoder.pkl'

# ── NPK guidance for each fertilizer type ────────────────────────────────────
# (Add or update these based on your dataset's fertilizer classes)
FERTILIZER_GUIDE = {
    'Urea': {
        'emoji': '🟡',
        'npk': 'N: 46%   P: 0%   K: 0%',
        'use': 'High-nitrogen fertilizer. Best for leafy growth stages and nitrogen-deficient soils.',
        'crops': 'Wheat, Rice, Maize, Sugarcane',
        'caution': 'Can cause soil acidification if over-applied. Use in split doses.'
    },
    'DAP': {
        'emoji': '🟤',
        'npk': 'N: 18%   P: 46%   K: 0%',
        'use': 'Di-Ammonium Phosphate. Excellent for root development and flowering.',
        'crops': 'Cotton, Oilseeds, Pulses, Vegetables',
        'caution': 'Apply at sowing time for best root uptake.'
    },
    '14-35-14': {
        'emoji': '🟢',
        'npk': 'N: 14%   P: 35%   K: 14%',
        'use': 'Balanced NPK. Good for crops needing all three macro-nutrients.',
        'crops': 'Most vegetables, Fruits',
        'caution': 'Monitor soil pH — best in neutral to slightly acidic soils.'
    },
    '28-28': {
        'emoji': '🔵',
        'npk': 'N: 28%   P: 28%   K: 0%',
        'use': 'Equal nitrogen and phosphorous. Good for phosphorous-deficient soils.',
        'crops': 'Paddy, Wheat, Groundnut',
        'caution': 'Pair with potassium source for complete nutrition.'
    },
    '17-17-17': {
        'emoji': '🟣',
        'npk': 'N: 17%   P: 17%   K: 17%',
        'use': 'Fully balanced NPK fertilizer. Ideal for maintaining soil nutrition.',
        'crops': 'Sugarcane, Maize, Vegetables, Fruits',
        'caution': 'Good for general maintenance but verify specific crop needs first.'
    },
    '20-20': {
        'emoji': '🟠',
        'npk': 'N: 20%   P: 20%   K: 0%',
        'use': 'High-N high-P fertilizer for nitrogen and phosphorous deficiencies.',
        'crops': 'Oilseeds, Pulses',
        'caution': 'Add potassium separately if needed.'
    },
    '10-26-26': {
        'emoji': '🔴',
        'npk': 'N: 10%   P: 26%   K: 26%',
        'use': 'Low nitrogen, high PK. For soils with adequate nitrogen but P and K deficiency.',
        'crops': 'Potato, Tomato, Banana, Citrus',
        'caution': 'Good for fruiting and grain-filling stages.'
    },
}


@st.cache_resource
def load_models():
    """Load all saved models and encoders once."""
    try:
        model     = joblib.load(MODEL_PATH)
        scaler    = joblib.load(SCALER_PATH)
        soil_enc  = joblib.load(SOIL_ENC_PATH)
        crop_enc  = joblib.load(CROP_ENC_PATH)
        label_enc = joblib.load(LABEL_ENC_PATH)
        return model, scaler, soil_enc, crop_enc, label_enc
    except FileNotFoundError as e:
        st.error(
            f"⚠️ Model files not found.\n\n"
            f"Run `python modules/fertilizer/train.py` first.\n\nError: {e}"
        )
        st.stop()


def run():
    """Main Streamlit page function."""

    st.title("🧪 Fertilizer Advisor")
    st.markdown(
        "Enter your **soil type**, **crop**, and **nutrient levels** to get "
        "an intelligent fertilizer recommendation."
    )
    st.markdown("---")

    model, scaler, soil_enc, crop_enc, label_enc = load_models()

    # ── Input layout ──────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🌍 Soil & Crop Selection")

        soil_type = st.selectbox(
            'Soil Type',
            options=list(soil_enc.classes_),
            help='Select the dominant soil type in your field'
        )
        crop_type = st.selectbox(
            'Crop Type',
            options=list(crop_enc.classes_),
            help='Select the crop you plan to grow'
        )
        st.markdown("")
        st.subheader("🌡 Environmental Conditions")
        temperature = st.number_input(
            'Temperature (°C)', min_value=0.0, max_value=55.0, value=26.0, step=0.5)
        humidity    = st.number_input(
            'Humidity (%)',     min_value=0.0, max_value=100.0, value=52.0, step=0.5)
        moisture    = st.number_input(
            'Soil Moisture (%)', min_value=0.0, max_value=100.0, value=38.0, step=0.5)

    with col2:
        st.subheader("🧪 Soil Nutrient Levels")
        st.caption("Current nutrient content in your soil (mg/kg)")

        nitrogen    = st.number_input(
            'Nitrogen (N)',     min_value=0,   max_value=200, value=37)
        potassium   = st.number_input(
            'Potassium (K)',    min_value=0,   max_value=200, value=0)
        phosphorous = st.number_input(
            'Phosphorous (P)',  min_value=0,   max_value=200, value=0)

        st.markdown("")
        st.info(
            "💡 **Tip:** If you don't have soil test results, use average values "
            "from your region's agricultural department."
        )

    # ── Input validation ──────────────────────────────────────────────────────
    errors = []
    if temperature < 0 or temperature > 60:
        errors.append("Temperature must be between 0°C and 60°C")
    if humidity < 0 or humidity > 100:
        errors.append("Humidity must be 0–100%")

    if errors:
        for e in errors:
            st.error(f"❌ {e}")
        return

    # ── Predict ───────────────────────────────────────────────────────────────
    if st.button("🔍 Recommend Fertilizer", type="primary",
                 use_container_width=True):

        with st.spinner("Analyzing soil composition..."):

            # Encode categorical inputs
            soil_encoded = soil_enc.transform([soil_type])[0]
            crop_encoded = crop_enc.transform([crop_type])[0]

            # Build feature array: same order as training
            # [Temparature, Humidity, Moisture, Nitrogen, Potassium, Phosphorous,
            #  Soil Type Encoded, Crop Type Encoded]
            raw_input = np.array([[
                temperature, humidity, moisture,
                nitrogen, potassium, phosphorous,
                soil_encoded, crop_encoded
            ]])

            scaled    = scaler.transform(raw_input)
            pred_idx  = model.predict(scaled)[0]
            fert_name = label_enc.classes_[pred_idx]

            # Confidence scores
            if hasattr(model, 'predict_proba'):
                proba    = model.predict_proba(scaled)[0]
                top3_idx = np.argsort(proba)[::-1][:3]
                top3_f   = label_enc.classes_[top3_idx]
                top3_c   = proba[top3_idx] * 100
            else:
                top3_f   = [fert_name]
                top3_c   = [100.0]

        # ── Display results ───────────────────────────────────────────────────
        st.success(f"**Recommended Fertilizer:** "
                   f"{FERTILIZER_GUIDE.get(fert_name, {}).get('emoji', '🧪')} "
                   f"**{fert_name}**")

        st.markdown("---")

        # Show NPK guidance card
        guide = FERTILIZER_GUIDE.get(fert_name)
        if guide:
            col_a, col_b = st.columns(2)

            with col_a:
                st.subheader(f"{guide['emoji']} {fert_name} — NPK Composition")
                st.metric(label="NPK Ratio", value=guide['npk'])
                st.markdown(f"**Best for crops:** {guide['crops']}")
                st.markdown(f"**How to use:** {guide['use']}")

            with col_b:
                st.subheader("⚠️ Application Notes")
                st.warning(guide['caution'])

                st.subheader("📊 Confidence Scores")
                for f, c in zip(top3_f, top3_c):
                    em = FERTILIZER_GUIDE.get(f, {}).get('emoji', '🧪')
                    c1, c2, c3 = st.columns([0.4, 2.5, 6])
                    c1.write(em)
                    c2.write(f"**{f}**")
                    c3.progress(int(c), text=f"{c:.1f}%")
        else:
            st.info(f"Fertilizer predicted: **{fert_name}**")
            for f, c in zip(top3_f, top3_c):
                st.metric(f, f"{c:.1f}%")

        st.markdown("---")
        st.caption("📌 Always consult your local agricultural extension office "
                   "before purchasing fertilizers in bulk.")