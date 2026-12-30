"""Page 3: Data Overview (modelling dataset, MetMalaysia weather record, OpenDOSM annual Kelantan data)."""
import plotly.graph_objects as go
import streamlit as st

import utils

LABELS = {
    "demand_mld": "Water demand (MLD)",
    "production_mld": "Production volume (MLD)",
    "temperature": "Average temperature (°C)",
    "rainfall": "Total rainfall (mm)",
    "humidity": "Relative humidity (%)",
    "population": "Population (thousand persons)",
    "tariff": "Domestic tariff, effective (RM/m³)",
    "raindays": "Number of rain days",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def dataset_tab(df):
    n_train = int(len(df) * utils.TRAIN_FRACTION)
    split_date = df["date"].iloc[n_train]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Monthly records", f"{len(df)}")
    c2.metric("Period", f"{df['date'].min():%b %Y} – {df['date'].max():%b %Y}")
    c3.metric("Training / testing", f"{n_train} / {len(df) - n_train} months")
    c4.metric("Average demand (MLD)", f"{df['demand_mld'].mean():,.1f}")

    st.subheader("Descriptive statistics")
    numeric = df.drop(columns=["date"])
    stats = numeric.describe().T[["mean", "std", "min", "max"]].round(2)
    stats.index = [LABELS.get(i, i) for i in stats.index]
    st.dataframe(stats, use_container_width=True)

    st.subheader("Time series")
    var = st.selectbox("Variable", list(numeric.columns), format_func=lambda v: LABELS.get(v, v), key="ds_var")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df[var], mode="lines+markers", name=LABELS.get(var, var),
                             line=dict(color=utils.PRIMARY)))
    lo, hi = float(df[var].min()), float(df[var].max())
    fig.add_trace(go.Scatter(x=[split_date, split_date], y=[lo, hi], mode="lines",
                             name="Train / test split", line=dict(color="red", dash="dash")))
    fig.update_layout(yaxis_title=LABELS.get(var, var), xaxis_title="Month", height=380,
                      hovermode="x unified", margin=dict(t=30))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("The red dashed line marks the chronological split: earlier months train the models, "
               "later months are held back for testing.")

    st.subheader("Correlation matrix")
    corr = numeric.corr().round(2)
    names = [LABELS.get(c, c) for c in corr.columns]
    heat = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale="RdBu",
                                text=corr.values, texttemplate="%{text:.2f}"))
    heat.update_layout(height=480, margin=dict(t=30))
    st.plotly_chart(heat, use_container_width=True)
    if not utils.DEMAND_IS_REAL:
        st.caption("Correlations that involve demand or production use placeholder data and carry no meaning yet.")

    with st.expander("View raw data"):
        st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                           file_name="master_dataset.csv", mime="text/csv")


def weather_tab(w):
    if w is None:
        st.info("data/weather_monthly.csv not found. Run `python src/prepare_weather.py` first.")
        return
    st.caption("Source: Jabatan Meteorologi Malaysia (MetMalaysia), Kota Bharu station. Real data.")
    w = w.assign(year=w["date"].dt.year, month=w["date"].dt.month)
    annual = w.groupby("year")["rainfall"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Record", f"{w['date'].min():%Y} – {w['date'].max():%Y}")
    c2.metric("Mean annual rainfall", f"{annual.mean():,.0f} mm")
    c3.metric("Mean temperature", f"{w['temperature'].mean():.1f} °C")
    c4.metric("Mean relative humidity", f"{w['humidity'].mean():.1f} %")

    st.subheader("Monthly record")
    var = st.selectbox("Variable", ["rainfall", "raindays", "temperature", "humidity"],
                       format_func=lambda v: LABELS[v], key="wx_var")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w["date"], y=w[var], name="Monthly", line=dict(color=utils.GREY, width=1)))
    fig.add_trace(go.Scatter(x=w["date"], y=w[var].rolling(12, min_periods=12).mean(), name="12-month average",
                             line=dict(color=utils.SECONDARY, width=3)))
    fig.update_layout(yaxis_title=LABELS[var], xaxis_title="Month", height=380, hovermode="x unified",
                      margin=dict(t=30))
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Seasonal pattern (average by calendar month)")
        m = w.groupby("month")[["rainfall", "temperature"]].mean()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=MONTHS, y=m["rainfall"], name="Rainfall (mm)", marker_color=utils.PRIMARY))
        fig.add_trace(go.Scatter(x=MONTHS, y=m["temperature"], name="Temperature (°C)", yaxis="y2",
                                 line=dict(color=utils.SECONDARY, width=3)))
        fig.update_layout(yaxis=dict(title="Rainfall (mm)"),
                          yaxis2=dict(title="Temperature (°C)", overlaying="y", side="right"),
                          height=360, margin=dict(t=30), legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
        wet = m["rainfall"].idxmax()
        st.caption(f"Wettest month on average: {MONTHS[wet - 1]} ({m['rainfall'].max():,.0f} mm), "
                   "reflecting the northeast monsoon.")
    with right:
        st.subheader("Annual rainfall")
        colours = [utils.SECONDARY if y >= 2021 else utils.PRIMARY for y in annual.index]
        fig = go.Figure(go.Bar(x=annual.index, y=annual.values, marker_color=colours))
        fig.update_layout(yaxis_title="Rainfall (mm)", height=360, margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Orange bars: the 2021–2025 modelling period.")

    with st.expander("View weather data"):
        st.dataframe(w.drop(columns=["year", "month"]), use_container_width=True)
        st.download_button("Download CSV", w.drop(columns=["year", "month"]).to_csv(index=False).encode("utf-8"),
                           file_name="weather_monthly.csv", mime="text/csv")


def annual_tab(a, tar):
    if a is None:
        st.info("data/kelantan_annual.csv not found. Run `python src/prepare_data.py` first.")
        return
    st.caption("Source: OpenDOSM (Kelantan rows only) and Kelantan water-rate regulations. Real data, annual. "
               "Water consumption is published only up to 2024 and production up to 2022.")
    w = a.dropna(subset=["consumption_total"])
    last = w.iloc[-1]
    last_prod = a.dropna(subset=["production"]).iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Consumption {int(last['year'])} (MLD)", f"{last['consumption_total']:,.0f}")
    c2.metric(f"Production {int(last_prod['year'])} (MLD)", f"{last_prod['production']:,.0f}")
    c3.metric(f"Production not consumed {int(last_prod['year'])}", f"{last_prod['unaccounted_pct']:.0f}%",
              help="(Production − recorded consumption) ÷ production. Includes non-revenue water losses.")
    pop = a.dropna(subset=["population"]).iloc[-1]
    c4.metric(f"Population {int(pop['year'])}", f"{pop['population']:,.0f} k")

    left, right = st.columns(2)
    with left:
        st.subheader("Water consumption and production")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=w["year"], y=w["consumption_domestic"], name="Domestic consumption",
                             marker_color=utils.PRIMARY))
        fig.add_trace(go.Bar(x=w["year"], y=w["consumption_nondomestic"], name="Non-domestic consumption",
                             marker_color="#aec7e8"))
        fig.add_trace(go.Scatter(x=w["year"], y=w["production"], name="Production",
                                 line=dict(color=utils.SECONDARY, width=3)))
        fig.update_layout(barmode="stack", yaxis_title="MLD", xaxis_title="Year", height=380,
                          margin=dict(t=30), legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Share of production not consumed")
        fig = go.Figure(go.Scatter(x=w["year"], y=w["unaccounted_pct"], mode="lines+markers",
                                   line=dict(color="#d62728", width=3)))
        fig.update_layout(yaxis_title="% of production", xaxis_title="Year", height=380, margin=dict(t=30),
                          yaxis=dict(range=[0, 70]))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("About half of the water produced in Kelantan is not recorded as consumption, "
                   "which is consistent with the high non-revenue water problem.")

    left, right = st.columns(2)
    with left:
        st.subheader("Population")
        p = a.dropna(subset=["population"])
        fig = go.Figure(go.Scatter(x=p["year"], y=p["population"], mode="lines+markers",
                                   line=dict(color=utils.PRIMARY, width=3)))
        fig.update_layout(yaxis_title="Thousand persons", xaxis_title="Year", height=330, margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Domestic water tariff")
        if tar is not None:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=tar["date"], y=tar["tariff"], name="Effective rate (30 m³/month)",
                                     line=dict(color=utils.SECONDARY, width=3, shape="hv")))
            fig.add_trace(go.Scatter(x=tar["date"], y=tar["dom_block1"], name="Block 1 (0–20 m³)",
                                     line=dict(color=utils.GREY, dash="dot", shape="hv")))
            fig.add_trace(go.Scatter(x=tar["date"], y=tar["dom_block3"], name="Block 3 (above 35 m³)",
                                     line=dict(color=utils.PRIMARY, dash="dot", shape="hv")))
            fig.update_layout(yaxis_title="RM per m³", height=330, margin=dict(t=30), legend=dict(orientation="h"))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Individual-meter domestic rates, Kelantan. The effective rate is the average price for a "
                       "household using 30 m³ a month (an assumption set in src/tariff.py).")
    with st.expander("View annual table"):
        st.dataframe(a, use_container_width=True)
        st.download_button("Download CSV", a.to_csv(index=False).encode("utf-8"),
                           file_name="kelantan_annual.csv", mime="text/csv")


def show(df):
    st.title("🗂️ Data Overview")
    utils.sample_data_banner()
    tab1, tab2, tab3 = st.tabs(["Modelling dataset (2021–2025)", "Weather record (MetMalaysia, 2006–2025)",
                                "Kelantan annual data (OpenDOSM)"])
    with tab1:
        dataset_tab(df)
    with tab2:
        weather_tab(utils.load_weather())
    with tab3:
        annual_tab(utils.load_annual(), utils.load_tariff())
