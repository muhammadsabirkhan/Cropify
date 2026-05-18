"""
Streamlit Page — Yield Predictor (Module 3)
File: app/pages/yield_page.py
"""

import os, sys
import streamlit as st
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

MODEL_PATH      = 'models/yield_model.pkl'
SCALER_PATH     = 'models/yield_scaler.pkl'
CROP_ENC_PATH   = 'models/yield_crop_encoder.pkl'
SEASON_ENC_PATH = 'models/yield_season_encoder.pkl'
STATE_ENC_PATH  = 'models/yield_state_encoder.pkl'
FEAT_COLS_PATH  = 'models/yield_feature_cols.pkl'
OPT_DEFAULTS    = 'models/yield_optional_defaults.pkl'
CSV_PATH        = 'data/crop_yield.csv'


@st.cache_resource
def load_models():
    try:
        model        = joblib.load(MODEL_PATH)
        scaler       = joblib.load(SCALER_PATH)
        crop_enc     = joblib.load(CROP_ENC_PATH)
        season_enc   = joblib.load(SEASON_ENC_PATH)
        state_enc    = joblib.load(STATE_ENC_PATH)
        feature_cols = joblib.load(FEAT_COLS_PATH)
        opt_defaults = joblib.load(OPT_DEFAULTS) if os.path.exists(OPT_DEFAULTS) else {}
        return model, scaler, crop_enc, season_enc, state_enc, feature_cols, opt_defaults
    except FileNotFoundError as e:
        st.error(
            f"Model files not found.\n\n"
            f"Run: `python -m modules.crop_yield.train` first.\n\nError: {e}"
        )
        st.stop()


@st.cache_data
def load_historical_data():
    try:
        df = pd.read_csv(CSV_PATH)
        df.columns = df.columns.str.strip()
        return df
    except Exception:
        return None


def run():
    st.title("📈 Yield Predictor")
    st.markdown(
        "Select your **crop**, **season**, and **state** to predict "
        "expected yield in kilograms per hectare."
    )
    st.markdown("---")

    (model, scaler, crop_enc, season_enc,
     state_enc, feature_cols, opt_defaults) = load_models()

    with st.expander("ℹ️ Model info", expanded=False):
        st.code(f"Features ({len(feature_cols)}): {feature_cols}")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🌿 Crop Details")
        crop   = st.selectbox('Crop Type',
                              options=sorted(crop_enc.classes_.tolist()))
        season = st.selectbox('Growing Season',
                              options=sorted(season_enc.classes_.tolist()),
                              help='Kharif=monsoon, Rabi=winter, Zaid=summer')
        state  = st.selectbox('State / Region',
                              options=sorted(state_enc.classes_.tolist()))

    with col2:
        st.subheader("📐 Farm & Environment")

        area = st.number_input(
            'Area (hectares)',
            min_value=0.1,
            value=1.0,
            step=0.5
            # No max_value — avoids StreamlitValueAboveMaxError
        )

        rainfall   = None
        fertilizer = None
        pesticide  = None

        if 'rainfall' in feature_cols:
            default_r = float(opt_defaults.get('rainfall', 100.0))
            st.caption(f"Dataset average: {default_r:,.1f} mm")
            rainfall = st.number_input(
                'Annual Rainfall (mm)',
                min_value=0.0,
                value=default_r,
                step=10.0
                # NO max_value — dataset values can be very large
            )

        if 'fertilizer' in feature_cols:
            default_f = float(opt_defaults.get('fertilizer', 1000.0))
            st.caption(f"Dataset average: {default_f:,.1f} kg")
            fertilizer = st.number_input(
                'Fertilizer used (kg)',
                min_value=0.0,
                value=default_f,
                step=max(1.0, round(default_f * 0.01, 1))
                # NO max_value — fertilizer values vary wildly across datasets
            )

        if 'pesticide' in feature_cols:
            default_p = float(opt_defaults.get('pesticide', 1.0))
            st.caption(f"Dataset average: {default_p:,.2f} tonnes")
            pesticide = st.number_input(
                'Pesticide used (tonnes)',
                min_value=0.0,
                value=default_p,
                step=max(0.01, round(default_p * 0.01, 2))
                # NO max_value
            )

    # ── Predict ───────────────────────────────────────────────────────────────
    if st.button("📊 Predict Yield", type="primary", use_container_width=True):
        with st.spinner("Calculating yield estimate..."):

            crop_idx   = crop_enc.transform([crop])[0]
            season_idx = season_enc.transform([season])[0]
            state_idx  = state_enc.transform([state])[0]

            # Build dict then extract in EXACT training column order
            input_dict = {
                'crop_enc':   crop_idx,
                'season_enc': season_idx,
                'state_enc':  state_idx,
                'area':       area,
            }
            if rainfall   is not None: input_dict['rainfall']   = rainfall
            if fertilizer is not None: input_dict['fertilizer'] = fertilizer
            if pesticide  is not None: input_dict['pesticide']  = pesticide

            raw_input = np.array([[input_dict[col] for col in feature_cols]])
            scaled    = scaler.transform(raw_input)
            log_pred  = model.predict(scaled)[0]

            yield_kgh = np.expm1(log_pred)
            total_kg  = yield_kgh * area
            total_ton = total_kg / 1000

        st.success(f"**Predicted Yield: {yield_kgh:,.1f} kg / hectare**")

        m1, m2, m3 = st.columns(3)
        m1.metric("Yield / Hectare",  f"{yield_kgh:,.1f} kg/ha")
        m2.metric("Total Production", f"{total_kg:,.0f} kg")
        m3.metric("In Tonnes",        f"{total_ton:,.2f} t")

        # Historical comparison
        st.markdown("---")
        st.subheader(f"📉 Historical Average — {crop}")
        df_hist = load_historical_data()
        if df_hist is not None:
            try:
                from modules.crop_yield.preprocessing import _detect_columns
                col_map = _detect_columns(df_hist)
                rename  = {v: k for k, v in col_map.items() if v != k}
                if rename:
                    df_hist = df_hist.rename(columns=rename)
                df_crop = df_hist[
                    (df_hist['crop'].str.lower() == crop.lower()) &
                    (df_hist['area'] > 0) &
                    (df_hist['production'] > 0)
                ].copy()

                if len(df_crop) > 0:
                    df_crop['Yield'] = df_crop['production'] / df_crop['area']
                    avg = df_crop['Yield'].mean()
                    pct = ((yield_kgh - avg) / avg) * 100
                    c1, c2 = st.columns(2)
                    c1.metric("Historical Average", f"{avg:,.1f} kg/ha")
                    c2.metric("vs Historical Avg",  f"{pct:+.1f}%")
                    year_col = next(
                        (c for c in df_crop.columns if 'year' in c.lower()), None)
                    if year_col:
                        trend = (df_crop.groupby(year_col)['Yield']
                                        .mean().reset_index())
                        trend.columns = ['Year', 'Avg Yield (kg/ha)']
                        st.line_chart(trend.set_index('Year'))
                else:
                    st.info(f"No historical records found for '{crop}'.")
            except Exception as e:
                st.caption(f"Trend chart unavailable: {e}")

        st.markdown("---")
        st.caption("Predictions based on historical agricultural data patterns.")