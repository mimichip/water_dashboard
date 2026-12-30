"""Page 4: Model Evaluation (transparent performance of RF, XGBoost, ANN and the hybrid)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import utils


def show(df):
    st.title("📈 Model Evaluation")
    st.caption("Performance on the unseen test period (the last 30% of months, never used for training or tuning).")
    utils.sample_data_banner()

    metrics = utils.load_metrics()
    table = pd.DataFrame(metrics["metrics"]).T
    n_train = int(len(df) * utils.TRAIN_FRACTION)
    n_test = len(df) - n_train
    st.info(f"Training: {n_train} months ({df['date'].iloc[0]:%b %Y} – {df['date'].iloc[n_train - 1]:%b %Y}) · "
            f"Testing: {n_test} months ({df['date'].iloc[n_train]:%b %Y} – {df['date'].iloc[-1]:%b %Y})")

    best_rmse = table["RMSE"].idxmin()
    c1, c2, c3 = st.columns(3)
    c1.metric("Lowest RMSE", best_rmse, f"{table.loc[best_rmse, 'RMSE']:.2f} MLD", delta_color="off")
    best_r2 = table["R2"].idxmax()
    c2.metric("Highest R²", best_r2, f"{table.loc[best_r2, 'R2']:.3f}", delta_color="off")
    c3.metric("Hybrid RMSE", f"{table.loc['Hybrid (Blend)', 'RMSE']:.2f} MLD"
              if "Hybrid (Blend)" in table.index else "n/a")

    st.subheader("Accuracy metrics")
    st.dataframe(table.round(3), use_container_width=True)
    with st.expander("What do these metrics mean?"):
        st.markdown(
            "- **MAE**: average size of the error, in MLD.\n"
            "- **RMSE**: like MAE but penalises large errors more, important for avoiding supply shortfalls.\n"
            "- **R²**: share of the variation in demand explained by the model (closer to 1 is better).")

    st.subheader("How the hybrid pair was chosen")
    st.markdown(f"The hybrid blends **{utils.hybrid_name()}**, chosen by {metrics['chosen_by']}.")
    sel = utils.load_selection()
    if sel is not None and not utils.DEMAND_IS_REAL:
        (a, b), (c, d) = sel["choose_years"], sel["check_years"]
        st.dataframe(pd.DataFrame(sel["table"]).rename(columns={
            "model": "Model", "rmse_choose": f"RMSE {a}–{b}, used to choose (MLD)",
            "rmse_check": f"RMSE {c}–{d}, check only (MLD)"}), hide_index=True, use_container_width=True)
        st.caption("Real yearly Kelantan consumption (OpenDOSM). Each year is forecast using only the years "
                   "before it. There are only 12 test years, so small differences are not meaningful.")
    else:
        st.dataframe(pd.DataFrame([{"Pair": " + ".join(p["pair"]), "Cross-validation RMSE (MLD)": round(p["cv_rmse"], 3)}
                                   for p in metrics["pairs"]]), hide_index=True, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Error comparison")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=table.index, y=table["MAE"], name="MAE", marker_color=utils.PRIMARY))
        fig.add_trace(go.Bar(x=table.index, y=table["RMSE"], name="RMSE", marker_color=utils.SECONDARY))
        fig.update_layout(barmode="group", yaxis_title="MLD", height=350, margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Blend weights")
        w = metrics["weights"]
        fig = go.Figure(go.Bar(x=list(w.keys()), y=list(w.values()), marker_color=utils.PRIMARY))
        fig.update_layout(yaxis_title="Weight", height=350, margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Weights are set from each model's cross-validation error on the training period only.")

    preds = utils.load_test_predictions()
    if preds is not None:
        st.subheader("Actual vs predicted (test period)")
        models = [c for c in preds.columns if c not in ("date", "demand_mld")]
        chosen = st.multiselect("Models to show", models, default=["Hybrid (Blend)"]
                                if "Hybrid (Blend)" in models else models[:1])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=preds["date"], y=preds["demand_mld"], name="Actual",
                                 line=dict(color="black", width=3)))
        for m in chosen:
            fig.add_trace(go.Scatter(x=preds["date"], y=preds[m], name=m, line=dict(dash="dash")))
        fig.update_layout(yaxis_title="MLD", height=380, hovermode="x unified", margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)

        if "Hybrid (Blend)" in preds.columns:
            st.subheader("Hybrid model residuals")
            resid = preds["demand_mld"] - preds["Hybrid (Blend)"]
            fig = go.Figure(go.Bar(x=preds["date"], y=resid,
                                   marker_color=["#d62728" if r < 0 else "#2ca02c" for r in resid]))
            fig.update_layout(yaxis_title="Actual − predicted (MLD)", height=300, margin=dict(t=30))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Negative (red) = the model over-predicted. Positive (green) = it under-predicted, "
                       "which is the riskier error for a water utility.")
    else:
        st.caption("Run `python src/train.py` to generate data/test_predictions.csv and see the plots.")

    st.caption(f"Note: the test set has only {n_test} monthly observations, so these metrics can change "
               "noticeably with a different test period.")
