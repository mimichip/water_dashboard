"""Page 2: Dashboard (scenario inputs in the sidebar + KPI cards, forecast and supply panels)."""
import plotly.graph_objects as go
import streamlit as st

import utils
from src.forecast import build_forecast, historical_growth_pct

# Drag-and-drop component (pip install streamlit-sortables). Falls back gracefully.
try:
    from streamlit_sortables import sort_items
    HAS_SORTABLES = True
except ImportError:
    HAS_SORTABLES = False

HORIZONS = [1, 5, 10, 15]


def show(df):
    artifacts = utils.get_artifacts()
    metrics = utils.load_metrics()
    weather = utils.load_weather()  # long MetMalaysia record, used for the monthly weather averages
    PRIMARY, SECONDARY, GREY = utils.PRIMARY, utils.SECONDARY, utils.GREY

    base_growth = round(historical_growth_pct(df), 1)
    default_capacity = int(round(df["production_mld"].max(), -1))

    # Values from the last visit (widget state is lost when you leave the page)
    saved = st.session_state.get("scenario", {})

    # -------------------------------------------------------------- sidebar inputs
    # Everything is inside a form, so the forecast only updates when the button is pressed.
    with st.sidebar:
        st.divider()
        st.subheader("💧 Input Parameters")
        with st.form("scenario_form"):
            horizon = st.radio("Prediction window", HORIZONS, horizontal=True,
                               index=HORIZONS.index(saved.get("horizon", 1)),
                               format_func=lambda y: f"{y} Yr")
            st.markdown("**Weather changes**")
            d_temp = st.slider("Temperature change (°C)", -3.0, 5.0,
                               float(saved.get("d_temp", 0.0)), 0.1)
            d_rain = st.slider("Rainfall change (%)", -50, 50, int(saved.get("d_rain", 0)), 5)
            d_hum = st.slider("Humidity change (%)", -15, 15, int(saved.get("d_hum", 0)), 1)
            st.markdown("**Socioeconomic**")
            pop_growth = st.slider("Population growth (% / year)", 0.0, 5.0,
                                   float(saved.get("pop_growth", base_growth)), 0.1)
            d_tariff = st.slider("Tariff change (RM per m³, effective domestic rate)", -0.3, 1.0,
                                 float(saved.get("d_tariff", 0.0)), 0.05)
            st.markdown("**Supply**")
            capacity = st.number_input("Production capacity (MLD)", 100, 2000,
                                       int(saved.get("capacity", default_capacity)), 10)
            st.form_submit_button("Recalculate Forecast", use_container_width=True, type="primary")

    st.session_state["scenario"] = dict(horizon=horizon, d_temp=d_temp, d_rain=d_rain, d_hum=d_hum,
                                        pop_growth=pop_growth, d_tariff=d_tariff, capacity=capacity)

    # -------------------------------------------------------------- run forecasts
    scenario = build_forecast(df, artifacts, horizon, d_temp, d_rain, d_hum, pop_growth, d_tariff,
                              weather_history=weather)
    baseline = build_forecast(df, artifacts, horizon, 0, 0, 0, base_growth, 0, weather_history=weather)

    first12_s = scenario["demand_mld"].iloc[:12].mean()
    first12_b = baseline["demand_mld"].iloc[:12].mean()
    variance_pct = (first12_s - first12_b) / first12_b * 100
    peak_row = scenario.loc[scenario["demand_mld"].idxmax()]
    gap_series = capacity - scenario["demand_mld"]
    min_gap = gap_series.min()

    # -------------------------------------------------------------- panels
    def panel_kpis():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Demand Expected (MLD)", f"{first12_s:,.1f}",
                  help="Average monthly demand over the first 12 forecast months")
        c2.metric("% Variance from Baseline", f"{variance_pct:+.2f}%",
                  delta=f"{variance_pct:+.2f}%", delta_color="inverse")
        c3.metric("Peak Demand (MLD)", f"{peak_row['demand_mld']:,.1f}",
                  help=f"Peak month: {peak_row['date']:%b %Y}")
        c4.metric("Minimum Supply Margin (MLD)", f"{min_gap:,.1f}",
                  delta="Shortfall risk" if min_gap < 0 else "Supply OK",
                  delta_color="inverse" if min_gap < 0 else "normal")

    def panel_forecast():
        st.subheader("Historical vs Predicted Water Demand")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["date"], y=df["demand_mld"], name="Historical",
                                 line=dict(color=GREY)))
        fig.add_trace(go.Scatter(x=baseline["date"], y=baseline["demand_mld"], name="Baseline forecast",
                                 line=dict(color=PRIMARY, dash="dash")))
        fig.add_trace(go.Scatter(x=scenario["date"], y=scenario["demand_mld"], name="Scenario forecast",
                                 line=dict(color=SECONDARY, width=3)))
        fig.add_hline(y=capacity, line_dash="dot", line_color="red",
                      annotation_text="Production capacity")
        fig.update_layout(yaxis_title="MLD (Millions of Liters per Day)", xaxis_title="Month",
                          hovermode="x unified", height=420, margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)
        wx = "2006–2025 MetMalaysia average" if weather is not None else "historical average"
        st.caption(f"Future weather = {wx} for each calendar month, plus the change you set in the sidebar.")
        if horizon > 1:
            st.caption("⚠️ Long horizons extrapolate beyond the 5 years of training data. "
                       "Treat them as scenario illustrations, not precise forecasts.")

    def panel_gap():
        st.subheader("Supply vs Demand Margin")
        show_ = scenario.iloc[:24]
        margin = capacity - show_["demand_mld"]
        fig = go.Figure(go.Bar(x=show_["date"], y=margin,
                               marker_color=["#d62728" if m < 0 else "#2ca02c" for m in margin]))
        fig.update_layout(yaxis_title="Capacity − Demand (MLD)", height=350, margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Green = surplus, red = shortfall. Showing up to the first 24 forecast months.")

    def panel_seasonal():
        st.subheader("Average Demand by Calendar Month")
        s = scenario.groupby(scenario["date"].dt.month)["demand_mld"].mean()
        b = baseline.groupby(baseline["date"].dt.month)["demand_mld"].mean()
        names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=names, y=b.reindex(range(1, 13)), name="Baseline", marker_color=PRIMARY))
        fig.add_trace(go.Bar(x=names, y=s.reindex(range(1, 13)), name="Scenario", marker_color=SECONDARY))
        fig.update_layout(barmode="group", yaxis_title="MLD", height=350, margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)

    def panel_models():
        import pandas as pd
        st.subheader("Model Performance (test set)")
        table = pd.DataFrame(metrics["metrics"]).T.round(3)
        st.dataframe(table, use_container_width=True)
        w = {k: f"{v:.2f}" for k, v in metrics["weights"].items()}
        st.caption(f"Blend weights: {w}. See the Model Evaluation page for more detail.")

    PANELS = {
        "KPI Cards": panel_kpis,
        "Demand Forecast": panel_forecast,
        "Supply Margin": panel_gap,
        "Monthly Pattern": panel_seasonal,
        "Model Performance": panel_models,
    }

    # -------------------------------------------------------------- main page
    st.title("FORECASTING WATER DEMAND & SUPPLY")
    st.caption("Kelantan regional network · Hybrid ML (Random Forest + XGBoost + ANN)")
    utils.sample_data_banner()

    if "sorter_version" not in st.session_state:
        st.session_state.sorter_version = 0

    panel_order = list(PANELS.keys())  # default order

    with st.expander("↕️ Drag to rearrange dashboard panels", expanded=False):
        if HAS_SORTABLES:
            # Pass a FIXED list; the component returns the order after the user drags.
            result = sort_items(list(PANELS.keys()), key=f"panel_sorter_{st.session_state.sorter_version}")
            if result and set(result) == set(PANELS):
                panel_order = result
            if st.button("Reset layout"):
                st.session_state.sorter_version += 1  # new key = component starts fresh
                st.rerun()
        else:
            st.warning("Install the drag-and-drop component: `pip install streamlit-sortables`")

    for name in panel_order:
        PANELS[name]()
        st.divider()
