import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
from scipy.optimize import differential_evolution

from data_generator import generate_extrusion_data

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Soap Extrusion Digital Twin",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# STYLE — clean corporate look
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main { background-color: #f7f8fa; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #000000; font-family: 'Segoe UI', sans-serif; }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e1e4e8;
        border-radius: 6px;
        padding: 16px 20px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    .status-pass { color: #1b7a3d; font-weight: 600; }
    .status-fail { color: #b3261e; font-weight: 600; }
    .section-divider { border-top: 1px solid #d9dde3; margin: 1.2rem 0; }
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.title("Soap Extrusion Digital Twin")
    st.caption("Process Analytics & Optimization Platform — Plodder Line")
with col_badge:
    st.markdown(
        "<div style='text-align:right; padding-top:22px; color:#5a6472; font-size:13px;'>"
        "Plant: Extrusion Unit 1<br>Model: XGBoost Multi-Output</div>",
        unsafe_allow_html=True
    )
st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# CACHED PIPELINE: data + model training
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    return generate_extrusion_data(10000)

@st.cache_resource
def train_model(df):
    features = ['TFM_pct', 'Moisture_pct', 'Screw_RPM', 'Vacuum_mbar',
                'Chiller_Temp_C', 'Plodder_Temp_C', 'Ambient_Temp_C']
    targets = ['Hardness_units', 'Energy_kWh_ton', 'Defect_Risk_pct']

    X = df[features]
    y = df[targets]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    base_model = xgb.XGBRegressor(
        objective='reg:squarederror', n_estimators=100,
        learning_rate=0.1, max_depth=5, random_state=42
    )
    multi_model = MultiOutputRegressor(base_model)
    multi_model.fit(X_train, y_train)

    y_pred = multi_model.predict(X_test)
    y_pred_df = pd.DataFrame(y_pred, columns=targets)

    metrics = {}
    for t in targets:
        metrics[t] = {
            "r2": r2_score(y_test[t], y_pred_df[t]),
            "mae": mean_absolute_error(y_test[t], y_pred_df[t])
        }

    return multi_model, features, targets, X_train, X_test, y_train, y_test, metrics

df_factory = load_data()
multi_model, features, targets, X_train, X_test, y_train, y_test, metrics = train_model(df_factory)

# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Select view",
    ["Overview", "Model Performance", "Live Shift Monitor", "Setpoint Optimizer"],
    label_visibility="collapsed"
)
st.sidebar.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
st.sidebar.caption(
    "Hardness is reported in penetrometer units (ASTM D1321). "
    "1 unit = 0.1 mm penetration. Acceptable range: 30–100 units; "
    "preferred: 40–75 units."
)

# ---------------------------------------------------------------------------
# PAGE 1 — OVERVIEW
# ---------------------------------------------------------------------------
if page == "Overview":
    st.subheader("Batch Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"<div class='metric-card'><div style='color:#5a6472;font-size:13px;'>Total Samples</div>"
                     f"<div style='font-size:26px;font-weight:700;'>{len(df_factory):,}</div></div>",
                     unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-card'><div style='color:#5a6472;font-size:13px;'>Avg. Hardness</div>"
                     f"<div style='font-size:26px;font-weight:700;'>{df_factory['Hardness_units'].mean():.1f} units</div></div>",
                     unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-card'><div style='color:#5a6472;font-size:13px;'>Avg. Energy</div>"
                     f"<div style='font-size:26px;font-weight:700;'>{df_factory['Energy_kWh_ton'].mean():.1f} kWh/ton</div></div>",
                     unsafe_allow_html=True)
    with c4:
        st.markdown(f"<div class='metric-card'><div style='color:#5a6472;font-size:13px;'>Avg. Defect Risk</div>"
                     f"<div style='font-size:26px;font-weight:700;'>{df_factory['Defect_Risk_pct'].mean():.1f}%</div></div>",
                     unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Distribution — Hardness (units)**")
        fig = px.histogram(df_factory, x="Hardness_units", nbins=50, color_discrete_sequence=["#2b5ea8"])
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                           plot_bgcolor="white", xaxis_title="Hardness (units)", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("**Distribution — Defect Risk (%)**")
        fig = px.histogram(df_factory, x="Defect_Risk_pct", nbins=50, color_discrete_sequence=["#b3261e"])
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                           plot_bgcolor="white", xaxis_title="Defect Risk (%)", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Input–Target Correlation Matrix**")
    corr = df_factory.corr(numeric_only=True)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("View raw sample data"):
        st.dataframe(df_factory.head(200), use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 2 — MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    st.subheader("Predictive Model Performance — Test Set")

    cols = st.columns(3)
    for i, t in enumerate(targets):
        with cols[i]:
            st.markdown(
                f"<div class='metric-card'>"
                f"<div style='color:#5a6472;font-size:13px;'>{t}</div>"
                f"<div style='font-size:24px;font-weight:700;'>R² {metrics[t]['r2']:.3f}</div>"
                f"<div style='color:#5a6472;font-size:13px;'>MAE {metrics[t]['mae']:.3f}</div>"
                f"</div>", unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Predicted vs Actual**")
    y_pred = multi_model.predict(X_test)
    y_pred_df = pd.DataFrame(y_pred, columns=targets, index=X_test.index)

    tabs = st.tabs(targets)
    for i, t in enumerate(targets):
        with tabs[i]:
            fig = px.scatter(x=y_test[t], y=y_pred_df[t], opacity=0.4,
                              labels={"x": f"Actual {t}", "y": f"Predicted {t}"},
                              color_discrete_sequence=["#2b5ea8"])
            lims = [min(y_test[t].min(), y_pred_df[t].min()), max(y_test[t].max(), y_pred_df[t].max())]
            fig.add_trace(go.Scatter(x=lims, y=lims, mode="lines", line=dict(color="#b3261e", dash="dash"),
                                      name="Ideal"))
            fig.update_layout(height=420, plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
    st.markdown("**Inter-target correlation (test set) — stated limitation**")
    st.caption(
        "The model trains each target independently (MultiOutputRegressor). "
        "It does not exploit correlation between targets below; a joint/chained "
        "model could potentially use this structure for improved accuracy."
    )
    st.dataframe(y_test.corr().round(3), use_container_width=True)

    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
    st.markdown("**Feature Importance — Defect Risk model**")
    defect_model = multi_model.estimators_[2]
    importance = pd.Series(defect_model.feature_importances_, index=features).sort_values(ascending=True)
    fig = px.bar(importance, orientation="h", color_discrete_sequence=["#2b5ea8"])
    fig.update_layout(height=380, showlegend=False, plot_bgcolor="white",
                       xaxis_title="Importance", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 3 — LIVE SHIFT MONITOR
# ---------------------------------------------------------------------------
elif page == "Live Shift Monitor":
    st.subheader("Live Digital Twin — 4-Hour Shift Simulation")

    time_steps = 240
    time_index = np.arange(time_steps)
    rng = np.random.default_rng(42)

    live_data = pd.DataFrame({
        'TFM_pct': rng.normal(72.0, 0.5, time_steps),
        'Moisture_pct': rng.normal(13.0, 0.2, time_steps),
        'Screw_RPM': rng.normal(30.0, 1.0, time_steps),
        'Vacuum_mbar': rng.normal(200.0, 5.0, time_steps),
        'Chiller_Temp_C': rng.normal(12.0, 0.3, time_steps),
        'Plodder_Temp_C': rng.normal(45.0, 0.5, time_steps),
        'Ambient_Temp_C': rng.normal(35.0, 1.0, time_steps)
    })

    drift_start = st.sidebar.slider("Fault onset (minute)", 20, 200, 60, key="drift_start") \
        if page == "Live Shift Monitor" else 60
    drift_rate = st.sidebar.slider("Degradation rate (mbar/min)", 0.5, 3.0, 1.5, 0.1, key="drift_rate")

    st.caption(f"Simulated fault: gradual vacuum-seal degradation (pump/seal wear), beginning at minute {drift_start}.")

    live_data.loc[drift_start:, 'Vacuum_mbar'] += np.arange(time_steps - drift_start) * drift_rate

    live_predictions = multi_model.predict(live_data[features])
    live_risk = live_predictions[:, 2]
    live_hardness = live_predictions[:, 0]
    live_energy = live_predictions[:, 1]

    baseline_window = min(30, drift_start)
    baseline_risk = live_risk[:baseline_window]
    control_limit = baseline_risk.mean() + 3 * baseline_risk.std()

    post_baseline_risk = live_risk[baseline_window:]
    breach_idx = int(np.argmax(post_baseline_risk > control_limit) + baseline_window) \
        if (post_baseline_risk > control_limit).any() else None

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"<div class='metric-card'><div style='color:#5a6472;font-size:13px;'>Current Defect Risk</div>"
                     f"<div style='font-size:26px;font-weight:700;'>{live_risk[-1]:.1f}%</div></div>",
                     unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-card'><div style='color:#5a6472;font-size:13px;'>Current Hardness</div>"
                     f"<div style='font-size:26px;font-weight:700;'>{live_hardness[-1]:.1f} units</div></div>",
                     unsafe_allow_html=True)
    with c3:
        breach_txt = f"Minute {breach_idx}" if breach_idx is not None else "Not breached"
        st.markdown(f"<div class='metric-card'><div style='color:#5a6472;font-size:13px;'>Control Limit Breach</div>"
                     f"<div style='font-size:26px;font-weight:700;'>{breach_txt}</div></div>",
                     unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time_index, y=live_data['Vacuum_mbar'], name="Vacuum (mbar)",
                              line=dict(color="#2b5ea8")))
    fig.add_vline(x=drift_start, line_dash="dash", line_color="#8a8f98",
                  annotation_text="Seal degradation begins")
    fig.update_layout(title="Sensor Feed: Vacuum Pressure", height=300, plot_bgcolor="white",
                       xaxis_title="Time (minutes)", yaxis_title="Pressure (mbar)")
    st.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=time_index, y=live_risk, name="Predicted Defect Risk (%)",
                               line=dict(color="#b3261e")))
    fig2.add_hline(y=control_limit, line_color="#7a1610", line_width=2,
                    annotation_text=f"Upper Control Limit ({control_limit:.1f}%, baseline mean+3σ)")
    fig2.add_vline(x=drift_start, line_dash="dash", line_color="#8a8f98")
    fig2.update_layout(title="Twin Output: Real-Time Defect Risk Prediction", height=340,
                        plot_bgcolor="white", xaxis_title="Time (minutes)", yaxis_title="Defect Risk (%)")
    st.plotly_chart(fig2, use_container_width=True)

    if breach_idx is not None:
        st.error(f"Alert: Predicted defect risk exceeded the control limit ({control_limit:.1f}%) "
                 f"at minute {breach_idx}. Recommend inspecting vacuum seal integrity.")
    else:
        st.success("Process remained within control limits for the full shift under current settings.")

# ---------------------------------------------------------------------------
# PAGE 4 — SETPOINT OPTIMIZER
# ---------------------------------------------------------------------------
elif page == "Setpoint Optimizer":
    st.subheader("Inverse Design — Optimal Machine Setpoints")
    st.caption("Finds process setpoints (RPM, vacuum, chiller, plodder temp) that minimize energy "
               "while meeting hardness and defect-risk targets, for a given formulation.")

    c1, c2, c3 = st.columns(3)
    with c1:
        fixed_tfm = st.number_input("TFM (%)", 65.0, 78.0, 72.0, 0.5)
    with c2:
        fixed_moisture = st.number_input("Moisture (%)", 10.0, 16.0, 13.0, 0.5)
    with c3:
        fixed_ambient = st.number_input("Ambient Temp (°C)", 20.0, 45.0, 35.0, 0.5)

    run = st.button("Run Optimizer", type="primary")

    HARDNESS_MIN, HARDNESS_MAX = 40.0, 75.0
    DEFECT_RISK_MAX = 8.0

    if run:
        energy_range = y_train['Energy_kWh_ton'].max() - y_train['Energy_kWh_ton'].min()
        PENALTY_SCALE = energy_range * 20

        def optimize_factory_settings(x):
            test_conditions = pd.DataFrame([{
                'TFM_pct': fixed_tfm, 'Moisture_pct': fixed_moisture,
                'Screw_RPM': x[0], 'Vacuum_mbar': x[1],
                'Chiller_Temp_C': x[2], 'Plodder_Temp_C': x[3],
                'Ambient_Temp_C': fixed_ambient
            }])
            predictions = multi_model.predict(test_conditions)[0]
            predicted_hardness, predicted_energy, predicted_risk = predictions

            # Penalty thresholds now match the pass/fail check below exactly -- previously the
            # optimizer searched against 5.0 while the final check graded against a different
            # number, so the search was solving the wrong problem.
            score = predicted_energy
            if predicted_hardness < HARDNESS_MIN:
                score += (HARDNESS_MIN - predicted_hardness) * PENALTY_SCALE
            if predicted_hardness > HARDNESS_MAX:
                score += (predicted_hardness - HARDNESS_MAX) * PENALTY_SCALE
            if predicted_risk > DEFECT_RISK_MAX:
                score += (predicted_risk - DEFECT_RISK_MAX) * PENALTY_SCALE
            return score

        bounds = [(15, 45), (100, 400), (5, 25), (35, 55)]

        with st.spinner("Searching parameter space..."):
            result = differential_evolution(optimize_factory_settings, bounds, strategy='best1bin', seed=42)

        optimal_rpm, optimal_vac, optimal_chiller, optimal_plodder = result.x
        final_conditions = pd.DataFrame([{
            'TFM_pct': fixed_tfm, 'Moisture_pct': fixed_moisture,
            'Screw_RPM': optimal_rpm, 'Vacuum_mbar': optimal_vac,
            'Chiller_Temp_C': optimal_chiller, 'Plodder_Temp_C': optimal_plodder,
            'Ambient_Temp_C': fixed_ambient
        }])
        final_preds = multi_model.predict(final_conditions)[0]

        hardness_ok = HARDNESS_MIN <= final_preds[0] <= HARDNESS_MAX
        risk_ok = final_preds[2] <= DEFECT_RISK_MAX

        st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
        st.markdown("**Recommended Machine Settings**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Screw RPM", f"{optimal_rpm:.1f}")
        c2.metric("Vacuum Pressure", f"{optimal_vac:.1f} mbar")
        c3.metric("Chiller Temp", f"{optimal_chiller:.1f} °C")
        c4.metric("Plodder Temp", f"{optimal_plodder:.1f} °C")

        st.markdown("**Resulting Product Quality & Energy**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Hardness", f"{final_preds[0]:.2f} units",
                   help=f"Target: {HARDNESS_MIN:.0f}\u2013{HARDNESS_MAX:.0f} units (ASTM D1321 preferred range)")
        c2.metric("Predicted Defect Risk", f"{final_preds[2]:.2f} %",
                   help=f"Target: below {DEFECT_RISK_MAX:.0f}% (physical floor is ~5.8% at best-case settings)")
        c3.metric("Specific Energy", f"{final_preds[1]:.2f} kWh/ton", help="Minimized")

        st.markdown("<br>", unsafe_allow_html=True)
        if hardness_ok and risk_ok:
            st.markdown("<span class='status-pass'>Constraint check: Hardness PASS | Defect Risk PASS</span>",
                        unsafe_allow_html=True)
            st.success("Feasible process settings found for this formulation.")
        else:
            st.markdown(
                f"<span class='{'status-pass' if hardness_ok else 'status-fail'}'>Hardness "
                f"{'PASS' if hardness_ok else 'FAIL'}</span> &nbsp;|&nbsp; "
                f"<span class='{'status-pass' if risk_ok else 'status-fail'}'>Defect Risk "
                f"{'PASS' if risk_ok else 'FAIL'}</span>", unsafe_allow_html=True
            )
            st.warning(
                "No feasible process setting exists within current machine bounds for this "
                "formulation. The values above are the closest achievable point, not a solution "
                "that meets spec. This indicates a formulation change is required — process "
                "tuning alone cannot bring this batch into spec."
            )
    else:
        st.info("Set the formulation parameters above and click Run Optimizer.")