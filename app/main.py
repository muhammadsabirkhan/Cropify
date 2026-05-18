"""
Cropify — Intelligent Crop Advisory Platform
Streamlit Multi-Page Application Entry Point

File: app/main.py

IMPORTANT: Run from the ROOT Cropify/ folder, not from inside app/
  CORRECT:  streamlit run app/main.py      (run from Cropify/)
  WRONG:    streamlit run main.py           (run from Cropify/app/)

Why imports say "from pages" not "from app.pages":
  main.py lives inside app/ folder.
  Python sees app/ as the working context.
  So pages/ is a direct neighbor, not app.pages.
"""

import sys
import os

# Fix Python path so all module imports work correctly
# Adds the Cropify/ root folder to sys.path
# This lets preprocessing.py do "from modules.crop.preprocessing import ..."
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import streamlit as st


def apply_transition_styles() -> None:
    """Add subtle entrance and hover transitions for page switches."""

    st.markdown(
        """
        <style>
            .stApp .main .block-container {
                animation: cropifyPageFade 220ms ease-out;
            }

            .stApp .main .block-container > div {
                transition: opacity 180ms ease, transform 180ms ease;
            }

            .stSidebar [data-testid="stRadio"] label {
                transition: background-color 160ms ease, transform 160ms ease, color 160ms ease;
            }

            .stSidebar [data-testid="stRadio"] label:hover {
                transform: translateX(2px);
            }

            @keyframes cropifyPageFade {
                from {
                    opacity: 0;
                    transform: translateY(8px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

# Page Configuration (must be FIRST streamlit command)
st.set_page_config(
    page_title="Cropify — Intelligent Crop Advisory",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_transition_styles()

# Sidebar navigation
with st.sidebar:
    st.markdown("# 🌾 Cropify")
    st.markdown("*Intelligent Agricultural Advisory*")
    st.markdown("---")

    page = st.sidebar.radio(
        "Navigate to:",
        options=[
            "🌾 Crop Advisor",
            "🧪 Fertilizer Advisor",
            "📈 Yield Predictor",
            "🍃 Disease Detector",
            "☁️ Weather Advisory",
        ],
        index=0
    )

    st.markdown("---")
    st.markdown("**About this platform**")
    st.caption(
        "Cropify uses Machine Learning to help farmers "
        "make data-driven decisions about crop selection, "
        "fertilizer use, disease management, and more."
    )
    st.markdown("---")
    st.caption("COMSATS Institute — BS(SE) Semester 6")
    st.caption("Machine Learning (CSC354)")

# Route to selected page
# NOTE: Import paths use "from pages.xxx" NOT "from app.pages.xxx"
# because main.py is already inside the app/ folder.

if page == "🌾 Crop Advisor":
    from pages import crop_page
    crop_page.run()

elif page == "🧪 Fertilizer Advisor":
    from pages import fertilizer_page
    fertilizer_page.run()

elif page == "📈 Yield Predictor":
    st.title("📈 Yield Predictor")
    st.info("Module 3 — Coming soon. Run modules/yield/train.py first.")

elif page == "🍃 Disease Detector":
    from pages import page4_disease
    page4_disease.run()

elif page == "☁️ Weather Advisory":
    from pages import page5_weather
    page5_weather.run()