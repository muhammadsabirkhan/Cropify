"""Streamlit page for Module 5: Weather-based crop advisory."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from modules.weather.predict import build_weather_scatter_figure, load_weather_bundle, predict_weather_cluster


ROOT_DIR = Path(__file__).resolve().parents[2]
BUNDLE_PATH = ROOT_DIR / "models" / "weather_cluster.pkl"


@st.cache_resource(show_spinner=False)
def load_cached_bundle():
    """Load the weather model bundle once per Streamlit session."""

    return load_weather_bundle(BUNDLE_PATH)


def run() -> None:
    """Render the weather advisory page."""

    st.title("☁️ Weather Advisory")
    st.markdown(
        "Enter local weather conditions to place your farm into a climate cluster and see the most suitable crops for that pattern."
    )
    st.markdown("---")

    try:
        bundle = load_cached_bundle()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        temperature = st.number_input("Temperature (°C)", min_value=-20.0, max_value=60.0, value=27.0, step=0.5)
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=68.0, step=0.5)
    with col2:
        wind_speed = st.number_input("Wind speed (km/h)", min_value=0.0, max_value=100.0, value=8.0, step=0.5)
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=120.0, step=1.0)

    validation_errors = []
    if not (-20.0 <= temperature <= 60.0):
        validation_errors.append("Temperature should stay between -20°C and 60°C.")
    if not (0.0 <= humidity <= 100.0):
        validation_errors.append("Humidity must be between 0% and 100%.")
    if wind_speed < 0:
        validation_errors.append("Wind speed cannot be negative.")
    if rainfall < 0:
        validation_errors.append("Rainfall cannot be negative.")

    if validation_errors:
        for message in validation_errors:
            st.error(message)
        return

    if st.button("Predict climate cluster", type="primary", use_container_width=True):
        with st.spinner("Classifying the weather pattern..."):
            prediction = predict_weather_cluster(
                temperature=temperature,
                humidity=humidity,
                wind_speed=wind_speed,
                rainfall=rainfall,
                bundle=bundle,
            )

        st.success(
            f"Cluster {prediction['cluster_id']}: {prediction['cluster_name']}"
        )
        st.info(prediction["description"])

        st.subheader("Recommended crops")
        for crop in prediction["recommended_crops"]:
            st.write(f"- {crop}")

        st.subheader("PCA cluster view")
        figure = build_weather_scatter_figure(bundle, prediction["projected_point"])
        st.plotly_chart(figure, use_container_width=True)

        st.caption(
            "The cluster ID is a pattern label, while the crop list is a climate-fit suggestion that should still be checked against local agronomic guidance."
        )
