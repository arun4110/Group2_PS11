"""
UI.py — Bearing Fault Detection System
Streamlit frontend for two-stage pipeline: Anomaly Detection + Fault Classification
Runs inference on ALL samples in both Dataset and Single File modes.
"""

import streamlit as st
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from scipy.io import loadmat

from inference import load_pipeline, predict
from testdataloader import load_test_dataset
from dataprocessor import preprocess_signal, envelope_spectrum, physics_features

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bearing Fault Detection",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
    .stApp { background: #0d0f14; color: #e8eaf0; }

    .hero {
        background: linear-gradient(135deg, #0d0f14 0%, #131720 50%, #0a1628 100%);
        border: 1px solid #1e2d45; border-radius: 16px;
        padding: 2.5rem 2rem 2rem 2rem; margin-bottom: 2rem;
        position: relative; overflow: hidden;
    }
    .hero::before {
        content: ''; position: absolute; top: -60px; right: -60px;
        width: 220px; height: 220px;
        background: radial-gradient(circle, #1e6fff22 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-title { font-size: 2.4rem; font-weight: 800; color: #ffffff; letter-spacing: -0.02em; margin: 0 0 0.4rem 0; }
    .hero-sub   { color: #6b7fa3; font-size: 1rem; font-family: 'JetBrains Mono', monospace; margin: 0; }
    .badge {
        display: inline-block; background: #1e2d45; color: #4a9eff;
        border: 1px solid #1e6fff44; border-radius: 6px;
        padding: 2px 10px; font-size: 0.75rem;
        font-family: 'JetBrains Mono', monospace;
        margin-right: 6px; margin-top: 0.8rem;
    }
    .section-header {
        font-size: 1.1rem; font-weight: 700; color: #a8c0e8;
        border-left: 3px solid #1e6fff; padding-left: 0.7rem;
        margin: 1.5rem 0 1rem 0;
    }
    .result-card {
        background: #131720; border: 1px solid #1e2d45;
        border-radius: 12px; padding: 1.2rem 1.4rem; margin: 0.5rem 0;
    }
    .result-label {
        font-size: 0.72rem; color: #4a6080;
        font-family: 'JetBrains Mono', monospace;
        text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 4px;
    }
    .result-value { font-size: 1.5rem; font-weight: 700; color: #ffffff; }
    .result-value.fault-normal { color: #22c55e; }
    .result-value.fault-inner  { color: #f59e0b; }
    .result-value.fault-outer  { color: #f97316; }
    .result-value.fault-ball   { color: #ef4444; }

    [data-testid="metric-container"] {
        background: #131720; border: 1px solid #1e2d45;
        border-radius: 12px; padding: 1rem 1.2rem;
    }
    [data-testid="metric-container"] label { color: #6b7fa3 !important; font-family: 'JetBrains Mono', monospace !important; font-size: 0.75rem !important; }
    [data-testid="metric-container"] [data-testid="stMetricValue"] { color: #ffffff !important; font-size: 1.6rem !important; font-weight: 700 !important; }

    .pill-anomaly { color: #ef4444; background: #ef444418; border: 1px solid #ef444444; border-radius: 20px; padding: 2px 12px; font-size: 0.85rem; font-family: 'JetBrains Mono', monospace; }
    .pill-normal  { color: #22c55e; background: #22c55e18; border: 1px solid #22c55e44; border-radius: 20px; padding: 2px 12px; font-size: 0.85rem; font-family: 'JetBrains Mono', monospace; }

    [data-testid="stSidebar"] { background: #0a0c10 !important; border-right: 1px solid #1e2d45 !important; }
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] p { color: #a8c0e8 !important; }

    .stButton > button {
        background: #1e6fff !important; color: #ffffff !important;
        border: none !important; border-radius: 8px !important;
        font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
        padding: 0.55rem 1.8rem !important;
    }
    .stButton > button:hover { opacity: 0.85 !important; }

    .conf-bar-bg   { background: #1e2d45; border-radius: 6px; height: 10px; margin-top: 6px; }
    .conf-bar-fill { height: 10px; border-radius: 6px; }
    hr { border-color: #1e2d45 !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
FAULT_COLORS = {"Normal": "#22c55e", "Inner": "#f59e0b", "Outer": "#f97316", "Ball": "#ef4444"}

def styled_plot(fig):
    fig.patch.set_facecolor("#131720")
    for ax in fig.get_axes():
        ax.set_facecolor("#0d0f14")
        ax.tick_params(colors="#6b7fa3")
        ax.xaxis.label.set_color("#6b7fa3")
        ax.yaxis.label.set_color("#6b7fa3")
        ax.title.set_color("#a8c0e8")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e2d45")
    return fig

def show_summary_charts(results, y_true=None):
    preds  = [r["predicted_label"] for r in results]
    conf   = [r["confidence"]      for r in results]
    faults = [r["fault_type"]      for r in results]
    scores = [r["anomaly_score"]   for r in results]

    # Metric cards
    if y_true is not None:
        acc = float(np.mean(np.array(preds) == y_true))
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Accuracy",   f"{acc*100:.2f}%")
        mc2.metric("Samples",    len(results))
        mc3.metric("Avg Conf.",  f"{np.mean(conf):.3f}")
        mc4.metric("Anomalies",  int(np.sum(np.array(preds) != 0)))
    else:
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Samples",   len(results))
        mc2.metric("Avg Conf.", f"{np.mean(conf):.3f}")
        mc3.metric("Anomalies", int(np.sum(np.array(preds) != 0)))

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(conf, bins=25, color="#1e6fff", edgecolor="#0d0f14", alpha=0.9)
        ax.set_title("Confidence Distribution")
        ax.set_xlabel("Confidence"); ax.set_ylabel("Count")
        st.pyplot(styled_plot(fig))

    with c2:
        unique, counts = np.unique(faults, return_counts=True)
        colors = [FAULT_COLORS.get(u, "#4a9eff") for u in unique]
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(unique, counts, color=colors, edgecolor="#0d0f14")
        ax.set_title("Fault Type Distribution")
        ax.set_xlabel("Fault Type"); ax.set_ylabel("Count")
        st.pyplot(styled_plot(fig))

    # Anomaly score timeline
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.plot(scores, color="#4a9eff", linewidth=0.7, alpha=0.85)
    ax.axhline(0.5, color="#ef4444", linewidth=1, linestyle="--", label="0.5 ref")
    ax.set_title("Anomaly Scores — All Samples")
    ax.set_xlabel("Sample Index"); ax.set_ylabel("Normalised Score")
    ax.legend(facecolor="#131720", edgecolor="#1e2d45", labelcolor="#a8c0e8")
    st.pyplot(styled_plot(fig))

def show_results_table(results, y_true=None):
    rows = []
    for r in results:
        row = {
            "Index":       r["sample_idx"],
            "Fault Type":  r["fault_type"],
            "Predicted":   r["predicted_label"],
            "Anom. Score": round(r["anomaly_score"], 4),
            "Confidence":  round(r["confidence"],    4),
        }
        if y_true is not None:
            row["True Label"] = int(y_true[r["sample_idx"]])
            row["Correct"]    = "✅" if row["True Label"] == row["Predicted"] else "❌"
        rows.append(row)

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, height=400)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Download Results CSV",
        data=csv,
        file_name="inference_results.csv",
        mime="text/csv",
    )


# ── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    return load_pipeline()

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <p class="hero-title">🔧 Bearing Fault Detection</p>
    <p class="hero-sub">Two-stage pipeline · Anomaly Detection + Fault Classification</p>
    <span class="badge">TransformerAE</span>
    <span class="badge">FaultClassifier</span>
    <span class="badge">Physics Features</span>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    st.markdown("---")
    mode = st.selectbox("Mode", ["Dataset Inference", "Single .mat File"])
    st.markdown("---")
    st.markdown("""
    <p style='font-size:0.78rem; color:#4a6080; font-family:JetBrains Mono,monospace;'>
    Stage 1 — Anomaly Detector<br>
    Stage 2 — Fault Classifier<br><br>
    Labels: Normal · Inner · Outer · Ball
    </p>
    """, unsafe_allow_html=True)

with st.spinner("Loading model checkpoints..."):
    try:
        ae_model, clf_model, threshold, label_map = load_models()
        st.success("✅ Models loaded successfully")
    except FileNotFoundError as e:
        st.error(f"❌ {e}")
        st.stop()


# ════════════════════════════════════════════════════════════════════════════════
# MODE 1 — FULL DATASET (all samples via testdataloader)
# ════════════════════════════════════════════════════════════════════════════════
if mode == "Dataset Inference":
    st.markdown('<div class="section-header">📊 Full Dataset — All Samples</div>', unsafe_allow_html=True)

    if st.button("▶  Run Inference on All Dataset Samples"):
        with st.spinner("Loading dataset..."):
            X, PHYS, y, _ = load_test_dataset()

        st.info(f"Dataset loaded: **{len(X)} samples** found.")

        with st.spinner(f"Running inference on all {len(X)} samples..."):
            results, final_labels = predict(
                ae_model, clf_model, threshold, label_map, X, PHYS, y
            )

        st.success(f"✅ Inference complete on **{len(results)} samples**")

        st.markdown('<div class="section-header">📈 Summary</div>', unsafe_allow_html=True)
        show_summary_charts(results, y_true=y)

        st.markdown('<div class="section-header">🗂 All Sample Results</div>', unsafe_allow_html=True)
        show_results_table(results, y_true=y)


# ════════════════════════════════════════════════════════════════════════════════
# MODE 2 — SINGLE .mat FILE (loops over every signal in the file)
# ════════════════════════════════════════════════════════════════════════════════
else:
    st.markdown('<div class="section-header">📁 Upload .mat File — All Samples</div>', unsafe_allow_html=True)
    st.caption("Every signal inside the uploaded file will be preprocessed and predicted.")

    uploaded = st.file_uploader("Upload a .mat file", type=["mat"])

    if uploaded:
        with st.spinner("Reading file..."):
            data = loadmat(uploaded)

        if "DS" not in data:
            st.error("❌ Invalid file: 'DS' key not found in .mat file.")
            st.stop()

        ds          = data["DS"][0, 0]
        signals_raw = np.array(ds[3])
        fs          = float(ds[4].ravel()[0])
        rpm         = float(ds[5].ravel()[0])

        # Ground-truth labels (optional — index 7)
        try:
            labels_raw = np.array(ds[7]).ravel()
        except Exception:
            labels_raw = np.array([])

        total_signals = len(signals_raw)
        st.info(f"File contains **{total_signals} signals** — processing all of them.")

        # ── Preprocess ALL signals ────────────────────────────────────────────
        X_list, PHYS_list, y_list = [], [], []
        skipped = 0

        progress = st.progress(0, text="Preprocessing signals...")
        for i in range(total_signals):
            sig_raw = signals_raw[i].ravel()
            sig, fs_new = preprocess_signal(sig_raw, fs)

            if sig is None:
                skipped += 1
                progress.progress((i + 1) / total_signals, text=f"Preprocessing {i+1}/{total_signals}...")
                continue

            freqs, spec = envelope_spectrum(sig, fs_new)
            phys = physics_features(
                sig, freqs, spec, rpm,
                bpfi_mult=5.415, bpfo_mult=3.585,
                bsf_mult=2.357,  ftf_mult=0.398,
                campaign_progress=0.5,
            )
            X_list.append(sig)
            PHYS_list.append(phys)

            if len(labels_raw) > i:
                y_list.append(int(labels_raw[i]))

            progress.progress((i + 1) / total_signals, text=f"Preprocessing {i+1}/{total_signals}...")

        progress.empty()

        if len(X_list) == 0:
            st.error("❌ No valid signals could be preprocessed from this file.")
            st.stop()

        X    = np.array(X_list,  dtype=np.float32)
        PHYS = np.array(PHYS_list, dtype=np.float32)
        y_true = np.array(y_list, dtype=int) if len(y_list) == len(X_list) else None

        st.success(
            f"✅ Preprocessed **{len(X)} / {total_signals}** signals" +
            (f" ({skipped} skipped — preprocess returned None)" if skipped else "")
        )

        # ── Inference on ALL preprocessed samples ─────────────────────────────
        with st.spinner(f"Running inference on {len(X)} samples..."):
            results, final_labels = predict(
                ae_model, clf_model, threshold, label_map, X, PHYS,
                y_true=y_true
            )

        st.success(f"✅ Inference complete on **{len(results)} samples**")

        # ── Summary charts & metrics ──────────────────────────────────────────
        st.markdown('<div class="section-header">📈 Summary</div>', unsafe_allow_html=True)
        show_summary_charts(results, y_true=y_true)

        # ── Per-sample signal viewer ──────────────────────────────────────────
        st.markdown('<div class="section-header">🔍 Inspect Individual Sample</div>', unsafe_allow_html=True)

        sample_idx = st.slider(
            "Select sample index to inspect",
            min_value=0, max_value=len(results) - 1, value=0
        )

        r       = results[sample_idx]
        sig_vis = X_list[sample_idx]
        freqs_v, spec_v = envelope_spectrum(sig_vis, fs_new)

        fault   = r["fault_type"]
        score   = r["anomaly_score"]
        conf    = r["confidence"]
        is_anom = r["predicted_label"] != 0
        fc      = f"fault-{fault.lower()}"
        pill    = '<span class="pill-anomaly">⚠ ANOMALY</span>' if is_anom else '<span class="pill-normal">✓ NORMAL</span>'
        conf_color = '#22c55e' if conf > 0.85 else ('#f59e0b' if conf > 0.6 else '#ef4444')

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Fault Type</div>
                <div class="result-value {fc}">{fault}</div>
                <br>{pill}
            </div>
            <div class="result-card">
                <div class="result-label">Anomaly Score</div>
                <div class="result-value">{score:.4f}</div>
            </div>
            <div class="result-card">
                <div class="result-label">Confidence</div>
                <div class="result-value">{conf:.4f}</div>
                <div class="conf-bar-bg">
                    <div class="conf-bar-fill" style="width:{int(conf*100)}%; background:{conf_color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if y_true is not None:
                true_lbl = y_true[sample_idx]
                correct  = "✅ Correct" if true_lbl == r["predicted_label"] else "❌ Wrong"
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">True Label</div>
                    <div class="result-value">{true_lbl} &nbsp; {correct}</div>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            fig, axes = plt.subplots(2, 1, figsize=(7, 4.5))
            axes[0].plot(sig_vis, color="#4a9eff", linewidth=0.7)
            axes[0].set_title(f"Vibration Signal — Sample {sample_idx}")
            axes[0].set_xlabel("Sample"); axes[0].set_ylabel("Amplitude")

            axes[1].plot(freqs_v, spec_v, color="#f59e0b", linewidth=0.8)
            axes[1].set_title("Envelope Spectrum")
            axes[1].set_xlabel("Frequency (Hz)"); axes[1].set_ylabel("Magnitude")
            axes[1].set_xlim(0, min(500, float(freqs_v.max())))

            fig.tight_layout(pad=1.5)
            st.pyplot(styled_plot(fig))

        # ── Full results table ────────────────────────────────────────────────
        st.markdown('<div class="section-header">🗂 All Sample Results</div>', unsafe_allow_html=True)
        show_results_table(results, y_true=y_true)