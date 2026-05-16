"""
Cropify — Intelligent Crop Advisory Platform
Streamlit Multi-Page Application Entry Point

File: app/main.py

Run with:
  streamlit run app/main.py

Pages:
  1. Crop Advisor       (Module 1 — Classification)
  2. Fertilizer Advisor (Module 2 — Classification)
  3. Yield Predictor    (Module 3 — Regression)
  4. Disease Detector   (Module 4 — CNN)
  5. Weather Advisory   (Module 5 — Clustering)
"""

import streamlit as st

# ── Page Configuration (must be FIRST streamlit command) ─────────────────────
st.set_page_config(
    page_title  = "Cropify — Intelligent Crop Advisory",
    page_icon   = "🌾",
    layout      = "wide",
    initial_sidebar_state = "expanded"
)

# ── Custom CSS for minor styling tweaks ──────────────────────────────────────
st.markdown("""
<style>
    .sidebar .sidebar-content { background-color: #f8fdf4; }
    .stButton > button { border-radius: 8px; }
    .stMetric { background: #f0f7ea; border-radius: 8px; padding: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("# 🌾 Cropify")
    st.markdown("*Intelligent Agricultural Advisory*")
    st.markdown("---")

    page = st.radio(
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

# ── Route to selected page ────────────────────────────────────────────────────
if page == "🌾 Crop Advisor":
    from app.pages import crop_page
    crop_page.run()

elif page == "🧪 Fertilizer Advisor":
    st.title("🧪 Fertilizer Advisor")
    st.info("Module 2 — Built by Member 2. Import and call fertilizer_page.run() here.")

elif page == "📈 Yield Predictor":
    st.title("📈 Yield Predictor")
    st.info("Module 3 — Built by Member 3. Import and call yield_page.run() here.")

elif page == "🍃 Disease Detector":
    st.title("🍃 Disease Detector")
    st.info("Module 4 — Built by Member 4. Import and call disease_page.run() here.")

elif page == "☁️ Weather Advisory":
    st.title("☁️ Weather Advisory")
    st.info("Module 5 — Built by Member 5. Import and call weather_page.run() here.")