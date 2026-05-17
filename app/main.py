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

# Page Configuration (must be FIRST streamlit command)
st.set_page_config(
    page_title="Cropify — Intelligent Crop Advisory",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
    st.title("🍃 Disease Detector")
    st.info("Module 4 — Coming soon. Run modules/disease/train.py first.")

elif page == "☁️ Weather Advisory":
    st.title("☁️ Weather Advisory")
    st.info("Module 5 — Coming soon. Run modules/weather/train.py first.")