"""EcoDyePredict Streamlit web application."""

import json
import os
import pathlib

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psutil
import streamlit as st

from src.config import DYE_INFO, FEATURE_LABELS, MODELS_DIR, PROCESSED_DIR, ROOT

MODELS_ROOT = ROOT / os.environ.get("ECODYE_MODELS", MODELS_DIR.name)
REGISTRY_FILE = MODELS_ROOT / "dye_registry.json"

st.set_page_config(page_title="EcoDyePredict · Pumpkin Seed Husk", page_icon="🌱", layout="wide")


@st.cache_resource
def load_dye_model(folder_path: str):
    """Load the cached joblib estimator and metrics JSON for a selected dye."""
    folder = pathlib.Path(folder_path)
    model_file = folder / "best_model.joblib"
    metrics_file = folder / "metrics.json"
    if not model_file.exists():
        model_file = MODELS_ROOT / "best_model.joblib"
        metrics_file = MODELS_ROOT / "metrics.json"
    return joblib.load(model_file), json.loads(metrics_file.read_text())


def predict_removal(model, feature_order: list[str], vals: dict[str, float]) -> float:
    """Predict dye removal (%) clamped to physical bounds [0, 100]."""
    pred = float(model.predict(pd.DataFrame([vals], columns=feature_order))[0])
    return min(max(pred, 0.0), 100.0)


# Sidebar: Dye selection & model metadata
with st.sidebar:
    st.header("🧪 Dye & Model Selection")

    if REGISTRY_FILE.exists():
        registry = json.loads(REGISTRY_FILE.read_text())
        dye_options = list(registry.keys())
    else:
        registry = {}
        dye_options = ["methylene blue"]

    selected_dye = st.selectbox(
        "Choose Dye to Model:",
        options=dye_options,
        index=0,
        format_func=lambda d: d.title(),
    )

    dye_slug = selected_dye.replace(" ", "_")
    dye_model_dir = MODELS_ROOT / dye_slug
    if not dye_model_dir.exists():
        dye_model_dir = MODELS_ROOT

    dye_meta = DYE_INFO.get(
        selected_dye,
        {
            "class": "Biomass Adsorption",
            "optimal_pH": "Standard",
            "mechanism": "Surface adsorption onto pumpkin seed husk biomacromolecules.",
            "notes": "Evaluated across standard operating conditions.",
        },
    )

    st.info(f"**Dye Class:** {dye_meta['class']}\n\n**Optimal pH:** {dye_meta['optimal_pH']}")

    if selected_dye in registry:
        reg_entry = registry[selected_dye]
        st.metric(
            label="Active Model Performance",
            value=f"R² = {reg_entry['test_r2']:.3f}",
            delta=f"{reg_entry['best_model']} · {reg_entry['rows']} rows",
        )

    st.divider()
    with st.expander("🖥️ System Health Monitor", expanded=False):
        mem = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=0.1)
        avail_gb = mem.available / (1024**3)
        total_gb = mem.total / (1024**3)
        st.caption(f"Hardware: **{psutil.cpu_count(logical=True)} CPU Threads** · **{total_gb:.1f} GB RAM**")
        st.progress(mem.percent / 100.0, text=f"RAM Used: {mem.percent}% ({avail_gb:.2f} GB free)")
        st.progress(min(cpu_pct / 100.0, 1.0), text=f"CPU Load: {cpu_pct:.1f}%")


if not (MODELS_ROOT / "best_model.joblib").exists():
    st.title("🌱 EcoDyePredict")
    st.error("No trained models found. Run `python src/train_all_dyes.py` first.")
    st.stop()

model, M = load_dye_model(str(dye_model_dir))
F = M["features"]

st.title("🌱 EcoDyePredict")
st.caption(
    f"Predicting wastewater dye removal (%) using **Pumpkin Seed Husk (PSH)** · "
    f"Active Dye: **{selected_dye.upper()}** · Best Algorithm: **{M['best']}**"
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["🎯 Predict & Optimize", "📊 Model Comparison", "🔍 Scientific Insights", "📖 Dataset & Methodology"]
)

with tab1:
    st.subheader(f"Screen Adsorption Conditions for {selected_dye.title()}")
    st.markdown(
        f"**Adsorption Mechanism:** {dye_meta['mechanism']}\n\n"
        "*Slider bounds match the experimental domain observed in the final dataset.*"
    )

    cols = st.columns(5)
    vals = {}
    for col, feat in zip(cols, F):
        lo, hi = M["ranges"][feat]
        with col:
            if lo == hi:
                st.metric(FEATURE_LABELS[feat], f"{lo:g}", help="Fixed condition in this dataset")
                vals[feat] = float(lo)
            else:
                step_val = float(max((hi - lo) / 100.0, 0.01))
                mid_val = float((lo + hi) / 2.0)
                vals[feat] = st.slider(FEATURE_LABELS[feat], float(lo), float(hi), mid_val, step=step_val)

    pred = predict_removal(model, F, vals)

    st.write("")
    m_col1, m_col2 = st.columns([1, 2])
    with m_col1:
        st.metric("Predicted Removal Efficiency", f"{pred:.2f} %")
    with m_col2:
        st.write("Removal Efficiency Gauge")
        st.progress(min(max(pred / 100.0, 0.0), 1.0))

    st.divider()
    st.subheader("Lowest PSH Dosage Reaching Target Removal")
    col_t1, col_t2 = st.columns([1, 2])
    with col_t1:
        target = st.slider("Target Removal (%)", 10, 95, 70)

    lo_dose, hi_dose = M["ranges"]["dosage_g_L"]
    dose_grid = np.linspace(lo_dose, hi_dose, 150)
    dose_preds = [predict_removal(model, F, {**vals, "dosage_g_L": float(d)}) for d in dose_grid]
    feasible = [(float(d), float(p)) for d, p in zip(dose_grid, dose_preds) if p >= target]

    with col_t2:
        if feasible:
            opt_dose, opt_pred = feasible[0]
            st.success(
                f"Minimum optimal PSH dosage: **{opt_dose:.2f} g/L** "
                f"(predicted removal: **{opt_pred:.1f}%**, target ≥ **{target}%**)."
            )
        else:
            st.warning(
                f"No dosage in the tested range ({lo_dose:g} – {hi_dose:g} g/L) achieves {target}% removal "
                f"under current conditions. Try adjusting pH, contact time, or concentration."
            )

    fig_dose = px.line(
        x=dose_grid,
        y=dose_preds,
        labels={"x": FEATURE_LABELS["dosage_g_L"], "y": "Predicted Removal (%)"},
        title=f"Predicted Removal vs. PSH Dosage for {selected_dye.title()}",
    )
    fig_dose.add_hline(y=target, line_dash="dash", line_color="red", annotation_text=f"Target {target}%")
    if feasible:
        fig_dose.add_vline(
            x=feasible[0][0],
            line_dash="dot",
            line_color="green",
            annotation_text=f"Min Optimal: {feasible[0][0]:.2f} g/L",
        )
    st.plotly_chart(fig_dose, width="stretch")

with tab2:
    st.subheader(f"Algorithm Benchmarks for {selected_dye.title()}")
    bench_rows = [
        {
            "Model": k,
            "CV R² (5-Fold Train)": round(v["cv_r2"], 3),
            "Test R² (Held-out)": round(v["test_r2"], 3),
            "Test RMSE (%)": round(v["test_rmse"], 2),
            "Test MAE (%)": round(v["test_mae"], 2),
            "Status": "🏆 Active Best" if k == M["best"] else "",
        }
        for k, v in M["models"].items()
    ]
    bench_df = pd.DataFrame(bench_rows)
    st.dataframe(bench_df, hide_index=True, width="stretch")
    st.caption(
        f"Trained on {M['n_train']} split rows and evaluated on {M['n_test']} held-out test rows "
        f"(total clean rows: {M['n_rows']}). Best model chosen by 5-fold CV R²."
    )

    chart_df = bench_df.melt(
        id_vars="Model",
        value_vars=["CV R² (5-Fold Train)", "Test R² (Held-out)"],
        var_name="Metric",
        value_name="R² Score",
    )
    fig_bench = px.bar(
        chart_df,
        x="Model",
        y="R² Score",
        color="Metric",
        barmode="group",
        range_y=[0, 1.05],
        title=f"Cross-Validation vs. Held-Out Test R² ({selected_dye.title()})",
    )
    st.plotly_chart(fig_bench, width="stretch")

    for warn in M.get("warnings", []):
        st.warning(f"⚠️ {warn}")

with tab3:
    st.subheader(f"Feature Importance & Residual Analysis for {selected_dye.title()}")
    col_a, col_b = st.columns(2)

    imp_df = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[f] for f in F],
            "Permutation Importance (Drop in R²)": [M["importance"].get(f, 0.0) for f in F],
        }
    ).sort_values("Permutation Importance (Drop in R²)")

    fig_imp = px.bar(
        imp_df,
        x="Permutation Importance (Drop in R²)",
        y="Feature",
        orientation="h",
        title="Permutation Feature Importance (Held-Out Test Set)",
    )
    col_a.plotly_chart(fig_imp, width="stretch")

    act = M["test_predictions"]["actual"]
    prd = M["test_predictions"]["predicted"]
    fig_res = go.Figure()
    fig_res.add_trace(
        go.Scatter(
            x=act,
            y=prd,
            mode="markers",
            name="Held-out Test Points",
            marker=dict(size=8, color="#10b981", opacity=0.85),
        )
    )
    fig_res.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            name="1:1 Perfect Fit",
            line=dict(dash="dash", color="#ef4444"),
        )
    )
    fig_res.update_layout(
        title="Predicted vs. Actual Removal Efficiency",
        xaxis_title="Actual Removal (%)",
        yaxis_title="Predicted Removal (%)",
    )
    col_b.plotly_chart(fig_res, width="stretch")

    st.divider()
    st.subheader("Interactive pH Sensitivity Curve (Current Conditions)")
    lo_ph, hi_ph = M["ranges"]["pH"]
    ph_grid = np.linspace(lo_ph, hi_ph, 120)
    ph_preds = [predict_removal(model, F, {**vals, "pH": float(ph_v)}) for ph_v in ph_grid]
    fig_ph = px.line(
        x=ph_grid,
        y=ph_preds,
        labels={"x": FEATURE_LABELS["pH"], "y": "Predicted Removal (%)"},
        title=f"Effect of Solution pH on {selected_dye.title()} Removal",
    )
    fig_ph.add_vline(
        x=vals["pH"],
        line_dash="dot",
        line_color="orange",
        annotation_text=f"Selected pH: {vals['pH']:.2f}",
    )
    st.plotly_chart(fig_ph, width="stretch")

with tab4:
    st.subheader("About EcoDyePredict & Final Dataset Summary")
    st.markdown(
        f"""
**Core Goal:** EcoDyePredict predicts the dye removal efficiency (%) of **pumpkin seed husk (PSH)** (`Cucurbita pepo`)
under varying wastewater treatment conditions using supervised machine learning.

### Active Dye Profile: **{selected_dye.title()}**
* **Dye Class:** {dye_meta['class']}
* **Optimal pH Window:** {dye_meta['optimal_pH']}
* **Adsorption Mechanism:** {dye_meta['mechanism']}
* **Observed Behavior:** {dye_meta['notes']}

### Modeling & Validation Methodology
* **Dataset Rows (this dye):** {M['n_rows']} clean rows ({M['n_train']} train / {M['n_test']} test)
* **Candidate Algorithms:** {", ".join(M['models'].keys())}
* **Validation Strategy:** Strict 80/20 train/test split with 5-fold GridSearchCV restricted to training folds.
"""
    )

    dataset_file = PROCESSED_DIR / f"dataset_{dye_slug}.csv"
    if dataset_file.exists():
        d = pd.read_csv(dataset_file)
        st.subheader(f"Feature Statistics & Data Preview ({selected_dye.title()})")
        st.dataframe(d[F + ["removal_pct"]].describe().round(2), width="stretch")

        with st.expander("View Clean Dataset Rows", expanded=False):
            st.dataframe(d.head(50), hide_index=True, width="stretch")

        st.download_button(
            label=f"⬇️ Download Clean {selected_dye.title()} Dataset (CSV)",
            data=d.to_csv(index=False).encode("utf-8"),
            file_name=f"dataset_{dye_slug}.csv",
            mime="text/csv",
        )
