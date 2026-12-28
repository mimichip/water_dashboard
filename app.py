"""Kelantan Water Demand Forecasting Dashboard (Streamlit + Plotly).

Run with:  streamlit run app.py
Structure: sidebar navigation (buttons) -> one module per page in pages_code/.
"""
import subprocess
import sys

import streamlit as st

import utils
from pages_code import (page_1_introduction, page_2_dashboard,
                        page_3_data_overview, page_4_model_evaluation)

st.set_page_config(page_title="Water Demand Forecasting", page_icon="💧", layout="wide")

# The first page in this list is the page that opens first.
PAGES = ["🏠 Introduction", "📊 Dashboard", "🗂️ Data Overview", "📈 Model Evaluation"]

if "page_selection" not in st.session_state:
    st.session_state.page_selection = PAGES[0]


def set_page(name):
    st.session_state.page_selection = name


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    try:
        st.image("logo.png", use_container_width=True)
    except Exception:
        pass  # no logo.png in the project folder: skip it
    st.markdown(
        "<h4 style='text-align:center;'>Machine Learning-Based Forecasting of Water "
        "Supply and Demand for Regional Water Supply Systems</h4>",
        unsafe_allow_html=True)
    st.divider()
    st.title("Navigation")
    for p in PAGES:
        st.button(p, on_click=set_page, args=(p,), use_container_width=True,
                  type="primary" if st.session_state.page_selection == p else "secondary",
                  key=f"nav_{p}")

# ------------------------------------------------------------------ routing
def train_now():
    with st.spinner("Training the models (about 1-2 minutes)..."):
        result = subprocess.run([sys.executable, "src/train.py"], capture_output=True, text=True)
    if result.returncode != 0:
        st.error("Training failed:\n\n" + result.stderr[-1500:])
        st.stop()
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()


if not utils.data_ready():
    st.error("Data files not found. Run `python src/prepare_data.py` first.")
    st.stop()

model_ok = utils.model_ready()
if model_ok:
    try:
        utils.get_artifacts()
    except Exception as exc:  # e.g. the model was saved with different library versions
        model_ok = False
        st.warning(f"The saved model could not be loaded ({type(exc).__name__}). It can be re-trained here.")
if not model_ok:
    st.info("No trained model is available yet.")
    if st.button("Train the model now", type="primary"):
        train_now()
    st.stop()

df = utils.load_data()
page = st.session_state.page_selection

if page == PAGES[0]:
    page_1_introduction.show(df, PAGES)
elif page == PAGES[1]:
    page_2_dashboard.show(df)
elif page == PAGES[2]:
    page_3_data_overview.show(df)
elif page == PAGES[3]:
    page_4_model_evaluation.show(df)
