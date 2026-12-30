"""Page 1: Introduction (first page of the dashboard)."""
import pandas as pd
import streamlit as st

import utils


def go_to(page):
    st.session_state.page_selection = page


def show(df, pages):
    st.title("💧 Water Demand Forecasting for Kelantan")
    st.subheader("Machine Learning-Based Forecasting of Water Supply and Demand for Regional Water Supply Systems")
    st.caption("Puteri Nur Syamimi binti Azmi (50226225046) · Bachelor of Mechatronics Engineering "
               "Technology with Honours, Universiti Kuala Lumpur · Supervisor: Madam Norzanah Md Said")
    utils.sample_data_banner()

    st.markdown(
        "This dashboard supports **Air Kelantan Sdn Bhd (AKSB)** in anticipating monthly water demand. "
        "It trains three machine learning models, combines two of them into one hybrid forecast and lets operators test "
        "scenarios such as hotter weather, heavier rain, population growth or a tariff change.")
    st.button("Open the dashboard →", on_click=go_to, args=(pages[1],), type="primary")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Background and problem")
        st.markdown(
            "- Kelantan, especially districts such as Kota Bharu, faces shortages of treated water as "
            "population and urbanisation grow.\n"
            "- Demand rises in hot, dry periods, which overloads the supply network.\n"
            "- Conventional statistical models such as ARIMA cannot capture the non-linear effects of "
            "weather, population and tariff, and operators rarely get forecasts in a usable form.")
    with right:
        st.subheader("Objectives")
        st.markdown(
            "1. Analyse the factors (consumption, climate, socioeconomic, tariff) that influence water demand.\n"
            "2. Develop and compare Random Forest, XGBoost, ANN and a two-model hybrid for monthly demand.\n"
            "3. Provide an interactive dashboard with KPIs to support decisions.")

    st.divider()
    st.subheader("How it works")
    steps = [("1. Data", "Kelantan weather, tariff, population and water records aligned to monthly values"),
             ("2. Split", "Chronological 70% training / 30% testing, no shuffling"),
             ("3. Models", "Random Forest, XGBoost and ANN tuned with time-series cross-validation"),
             ("4. Hybrid", f"Weighted blend of two forecasts: {utils.hybrid_name()}"),
             ("5. Dashboard", "Scenario inputs, KPIs, charts and model evaluation")]
    for col, (head, text) in zip(st.columns(len(steps)), steps):
        with col:
            st.markdown(f"**{head}**")
            st.caption(text)

    st.divider()
    st.subheader("Data sources and status")
    table = pd.DataFrame(
        [{"Data": d, "Source": s, "Status": "✅ Real data" if ok else "🕓 Placeholder (awaiting real data)"}
         for d, s, ok in utils.DATA_STATUS])
    extra = pd.DataFrame([{"Data": "Annual water consumption and production (used to choose the hybrid pair)",
                           "Source": "OpenDOSM, Kelantan, annual (consumption to 2024, production to 2022)", "Status": "✅ Real data"}])
    st.dataframe(pd.concat([table, extra], ignore_index=True), hide_index=True, use_container_width=True)
    st.caption("All data are for Kelantan only. The modelling period is January 2021 to December 2025 "
               "(60 months). OpenDOSM publishes water consumption only as annual totals up to 2024, so the "
               "monthly demand needed for training must come from AKSB.")

    st.divider()
    st.subheader("Pages")
    st.markdown(
        f"- **{pages[1]}**: set scenario inputs in the sidebar, then press *Recalculate Forecast*.\n"
        f"- **{pages[2]}**: the modelling dataset, the 20-year weather record and the Kelantan annual data.\n"
        f"- **{pages[3]}**: MAE, RMSE and R² of each model and the hybrid, on the unseen test period.")

    with st.expander("Limitations"):
        st.markdown(
            "- The models are trained on a short record (60 months), so accuracy can vary with the test period.\n"
            "- Weather comes from a single station (Kota Bharu), used here to represent Kelantan.\n"
            "- Forecasts beyond about one year extrapolate past the training data and are scenario "
            "illustrations, not validated forecasts.\n"
            "- Future weather is assumed to equal the long-term average for each calendar month plus the "
            "user's change.\n"
            "- Data are state-level aggregates, so differences between districts are not captured.")
