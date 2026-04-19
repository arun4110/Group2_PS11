"""
pipeline_evaluate.py
====================
Comprehensive metrics and plots for the full two-stage pipeline.

Covers
------
* Classification performance  — Accuracy, Macro-F1, Precision, Recall
* False-positive control      — FPR on Normal / OOD / external-disturbance
* Robustness                  — per-speed / operating-condition breakdown
* Multimodal fusion quality   — modality-ablation study (each branch)
* Efficiency                  — inference-time statistics
* Reporting                   — Confusion matrix, ROC / PR curves,
                                Calibration / confidence analysis,
                                Ablation table, OOD / anomaly-detection perf.

Outputs
-------
outputs/pipeline_results.png      — 12-panel master figure
outputs/pipeline_summary.txt      — full text report

Public API
----------
  evaluate_pipeline(...)   -> dict of scalar metrics   (text report + txt file)
  save_pipeline_plots(...) -> None                      (saves PNG)
  run_full_evaluation(...) -> dict                      (both in one call)

Rich-input helpers (call from main.py / model_and_train.py)
-----------------------------------------------------------
  collect_classifier_probs(...)    -> (N, n_cls) probability matrix
  run_ablation_on_pipeline(...)    -> {'branch': final_labels_array}
  measure_inference_times(...)     -> per-sample latency array (ms)

All optional parameters default to None — fully backward-compatible with
the original two-argument call style used in main.py / model_and_train.py.
"""

from __future__ import annotations

import os
import textwrap
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# ─────────────────────────────────────────────────────────────────────────────
# THEME  (matches evaluate.py palette)
# ─────────────────────────────────────────────────────────────────────────────
DARK   = "#0d1117"; PANEL  = "#161b22"; BORDER = "#30363d"
ACCENT = "#58a6ff"; GREEN  = "#3fb950"; ORANGE = "#d29922"
RED    = "#f85149"; PURPLE = "#bc8cff"; TEXT   = "#e6edf3"; MUTED  = "#8b949e"
TEAL   = "#39d353"; PINK   = "#ff7b72"

CMAP_CONF = LinearSegmentedColormap.from_list("conf", [DARK, "#1f4068", ACCENT], N=256)
CLASS_COLORS = [GREEN, ACCENT, ORANGE, PURPLE, RED, TEAL, PINK]


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor":  DARK,   "axes.facecolor":   PANEL,
        "axes.edgecolor":    BORDER, "axes.labelcolor":  TEXT,
        "axes.titlecolor":   TEXT,   "xtick.color":      MUTED,
        "ytick.color":       MUTED,  "text.color":       TEXT,
        "grid.color":        BORDER, "grid.linestyle":   "--",
        "grid.alpha":        0.5,    "font.family":      "monospace",
        "legend.facecolor":  PANEL,  "legend.edgecolor": BORDER,
        "legend.labelcolor": TEXT,
    })


# ─────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _colorbar(im, ax: plt.Axes) -> None:
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _annotate_cm(ax: plt.Axes, cm: np.ndarray, fontsize: int = 10,
                 show_norm: bool = False, cm_norm: Optional[np.ndarray] = None) -> None:
    """Annotate each cell of a confusion matrix."""
    thresh = 0.5 if (show_norm and cm_norm is not None) else cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            bg_val = cm_norm[i, j] if (show_norm and cm_norm is not None) else cm[i, j]
            txt    = (f"{cm_norm[i,j]:.2f}\n({cm[i,j]})"
                      if (show_norm and cm_norm is not None)
                      else str(cm[i, j]))
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=fontsize, fontweight="bold",
                    color=DARK if bg_val > thresh else TEXT)


def _safe_roc(y_bin: np.ndarray, scores: np.ndarray
              ) -> Tuple[np.ndarray, np.ndarray, float]:
    if len(np.unique(y_bin)) < 2:
        d = np.linspace(0, 1, 10)
        return d, d, float("nan")
    fpr, tpr, _ = roc_curve(y_bin, scores)
    return fpr, tpr, float(roc_auc_score(y_bin, scores))


def _safe_pr(y_bin: np.ndarray, scores: np.ndarray
             ) -> Tuple[np.ndarray, np.ndarray, float]:
    if len(np.unique(y_bin)) < 2:
        d = np.linspace(0, 1, 10)
        return d, np.ones(10), float("nan")
    prec, rec, _ = precision_recall_curve(y_bin, scores)
    return rec, prec, float(average_precision_score(y_bin, scores))


def _placeholder(ax: plt.Axes, msg: str, title: str = "") -> None:
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center",
            color=MUTED, fontsize=9, transform=ax.transAxes)
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold", color=TEXT)


# ─────────────────────────────────────────────────────────────────────────────
# RICH-INPUT COLLECTION HELPERS
# (call these in main.py / model_and_train.py to produce the optional inputs)
# ─────────────────────────────────────────────────────────────────────────────

def collect_classifier_probs(
    model,
    X_anomaly: np.ndarray,
    PHYS_anomaly: np.ndarray,
    n_total: int,
    anomaly_mask: np.ndarray,
    n_cls_full: int,
) -> np.ndarray:
    """
    Run the classifier on anomaly-flagged samples and return a full-length
    (N, n_cls_full) probability matrix in the ORIGINAL label space.

    Column 0  = Normal  (filled with 1.0 for non-anomaly rows)
    Columns 1+ = fault classes in ascending label order

    Parameters
    ----------
    model         : trained FaultClassifier (eval mode)
    X_anomaly     : raw vibration signals for anomaly-flagged rows (N_anom, L)
    PHYS_anomaly  : physics features for anomaly-flagged rows      (N_anom, F)
    n_total       : total number of eval samples
    anomaly_mask  : boolean mask of length n_total (True = anomaly-flagged)
    n_cls_full    : total classes including Normal (e.g. 4 for labels 0,1,2,3)

    Returns
    -------
    probs : np.ndarray of shape (n_total, n_cls_full), float32
    """
    probs_full = np.zeros((n_total, n_cls_full), dtype=np.float32)
    # Normal-flagged samples → 100% Normal confidence
    probs_full[~anomaly_mask, 0] = 1.0

    if anomaly_mask.sum() == 0:
        return probs_full

    model.eval()
    X_t = torch.tensor(X_anomaly).unsqueeze(1).float()
    P_t = torch.tensor(PHYS_anomaly).float()

    all_probs = []
    with torch.no_grad():
        for i in range(0, len(X_t), 128):
            logits = model(X_t[i:i+128], P_t[i:i+128])
            all_probs.append(torch.softmax(logits, dim=1).numpy())

    fault_probs  = np.concatenate(all_probs)       # (N_anom, n_fault_cls)
    n_fault_cols = min(fault_probs.shape[1], n_cls_full - 1)
    probs_full[anomaly_mask, 1:1+n_fault_cols] = fault_probs[:, :n_fault_cols]
    return probs_full


def run_ablation_on_pipeline(
    model,
    X_eval: np.ndarray,
    PHYS_eval: np.ndarray,
    anomaly_mask: np.ndarray,
    inv_map: dict,
) -> Dict[str, np.ndarray]:
    """
    Compute end-to-end final_labels when each modality branch is zeroed.

    Returns
    -------
    {'Vibration': final_labels_array, 'Physics': final_labels_array}
    Each array is length N, in original label space (0=Normal, 1+=fault).
    """
    n_total = len(X_eval)
    if anomaly_mask.sum() == 0:
        zeros = np.zeros(n_total, dtype=int)
        return {"Vibration": zeros.copy(), "Physics": zeros.copy()}

    model.eval()
    X_t = torch.tensor(X_eval[anomaly_mask]).unsqueeze(1).float()
    P_t = torch.tensor(PHYS_eval[anomaly_mask]).float()

    ablation_results: Dict[str, np.ndarray] = {}
    branches = {
        "Vibration": (X_t,                   torch.zeros_like(P_t)),
        "Physics":   (torch.zeros_like(X_t), P_t),
    }
    for name, (xb, pb) in branches.items():
        preds_list = []
        with torch.no_grad():
            for i in range(0, len(xb), 128):
                logits = model(xb[i:i+128], pb[i:i+128])
                preds_list.append(logits.argmax(dim=1).numpy())
        remapped = np.concatenate(preds_list)
        original = np.array([inv_map.get(int(p), 1) for p in remapped])
        final    = np.zeros(n_total, dtype=int)
        final[anomaly_mask] = original
        ablation_results[name] = final

    return ablation_results


def measure_inference_times(
    ae_model,
    clf_model,
    PHYS_eval: np.ndarray,
    X_eval: np.ndarray,
    threshold: float,
    n_warmup: int = 10,
) -> np.ndarray:
    """
    Measure per-sample end-to-end pipeline latency in milliseconds.
    Includes Stage-1 AE and (if flagged anomaly) Stage-2 classifier.

    Returns
    -------
    times_ms : np.ndarray, shape (N - n_warmup,)
    """
    ae_model.eval()
    if clf_model is not None:
        clf_model.eval()

    times  = []
    X_t    = torch.tensor(X_eval).unsqueeze(1).float()
    PHYS_t = torch.tensor(PHYS_eval).float()

    with torch.no_grad():
        for i in range(len(PHYS_eval)):
            pb = PHYS_t[i:i+1]
            t0 = time.perf_counter()
            err = ae_model.reconstruction_error(pb).item()
            if err > threshold and clf_model is not None:
                xb = X_t[i:i+1]
                _  = clf_model(xb, pb)
            dt = (time.perf_counter() - t0) * 1000
            if i >= n_warmup:
                times.append(dt)

    return np.array(times, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS  (text report)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_pipeline(
    y_true: np.ndarray,
    final_labels: np.ndarray,
    anomaly_preds: np.ndarray,
    recon_errors: np.ndarray,
    threshold: float,
    label_names: Dict[int, str],
    *,
    anomaly_scores: Optional[np.ndarray] = None,
    final_probs: Optional[np.ndarray] = None,
    speed_labels: Optional[np.ndarray] = None,
    modality_ablation: Optional[Dict[str, np.ndarray]] = None,
    inference_times_ms: Optional[np.ndarray] = None,
    ood_mask: Optional[np.ndarray] = None,
    out_dir: str = ".",
) -> Dict[str, float]:
    """
    Compute and print the full pipeline evaluation report.

    Parameters
    ----------
    y_true            : Ground-truth integer labels (0 = Normal).
    final_labels      : Pipeline's final predicted labels.
    anomaly_preds     : Stage-1 binary output (0=Normal, 1=Anomaly).
    recon_errors      : Per-sample AE reconstruction MSE.
    threshold         : AE decision threshold.
    label_names       : {int: str} label name map.
    anomaly_scores    : Continuous anomaly score (defaults to recon_errors).
    final_probs       : (N, C) softmax probabilities — enables ROC/PR/calibration.
    speed_labels      : Folder / operating-condition index per sample.
    modality_ablation : {'branch': predicted_labels} — ablation results.
    inference_times_ms: Per-sample end-to-end latency in ms.
    ood_mask          : Boolean mask for OOD / external-disturbance samples.
    out_dir           : Output directory.

    Returns
    -------
    dict with scalar metrics.
    """
    if anomaly_scores is None:
        anomaly_scores = recon_errors.copy()

    present   = sorted(np.unique(y_true).tolist())
    cls_names = [label_names.get(l, f"cls{l}") for l in present]

    # ── End-to-end classification ─────────────────────────────────────────
    acc  = accuracy_score(y_true, final_labels)
    f1   = f1_score(y_true, final_labels, average="macro", zero_division=0)
    prec = precision_score(y_true, final_labels, average="macro", zero_division=0)
    rec  = recall_score(y_true, final_labels, average="macro", zero_division=0)

    # ── Stage-1 binary ────────────────────────────────────────────────────
    true_binary = (y_true != 0).astype(int)
    ae_acc = accuracy_score(true_binary, anomaly_preds)
    ae_f1  = f1_score(true_binary, anomaly_preds, average="macro", zero_division=0)

    # ── False-positive control ─────────────────────────────────────────────
    normal_mask = y_true == 0
    fpr_normal  = float(anomaly_preds[normal_mask].mean()) if normal_mask.any() else float("nan")
    fpr_ood     = float("nan")
    if ood_mask is not None and ood_mask.any():
        fpr_ood = float(anomaly_preds[ood_mask].mean())

    # ── Robustness per folder / speed ────────────────────────────────────
    speed_acc_str = "  (speed_labels not provided)"
    if speed_labels is not None:
        speeds = np.unique(speed_labels)
        lines  = []
        for sp in speeds:
            m   = speed_labels == sp
            sac = accuracy_score(y_true[m], final_labels[m])
            sf1 = f1_score(y_true[m], final_labels[m], average="macro", zero_division=0)
            lines.append(
                f"    Folder/Speed {sp:>3} | n={m.sum():>4} | "
                f"Acc={sac:.4f}  Macro-F1={sf1:.4f}"
            )
        speed_acc_str = "\n".join(lines)

    # ── Modality ablation ─────────────────────────────────────────────────
    ablation_str = "  (modality_ablation not provided)"
    if modality_ablation:
        header = f"  {'Branch':<22} {'Acc':>8} {'ΔAcc':>8} {'F1':>8} {'ΔF1':>8}"
        lines  = [header, "  " + "─" * 56,
                  f"  {'Full pipeline':<22} {acc:>8.4f} {'—':>8} {f1:>8.4f} {'—':>8}"]
        for branch, preds in modality_ablation.items():
            b_acc = accuracy_score(y_true, preds)
            b_f1  = f1_score(y_true, preds, average="macro", zero_division=0)
            lines.append(
                f"  {'w/o '+branch:<22} {b_acc:>8.4f} {acc-b_acc:>+8.4f} "
                f"{b_f1:>8.4f} {f1-b_f1:>+8.4f}"
            )
        ablation_str = "\n".join(lines)

    # ── Efficiency ────────────────────────────────────────────────────────
    inf_str = "  (inference_times_ms not provided)"
    if inference_times_ms is not None and len(inference_times_ms) > 0:
        inf_str = (
            f"  Mean latency  : {inference_times_ms.mean():.2f} ms\n"
            f"  P50 latency   : {np.percentile(inference_times_ms, 50):.2f} ms\n"
            f"  P95 latency   : {np.percentile(inference_times_ms, 95):.2f} ms\n"
            f"  P99 latency   : {np.percentile(inference_times_ms, 99):.2f} ms\n"
            f"  Throughput    : {1000/inference_times_ms.mean():.1f} samples/s\n"
        )

    # ── Multiclass ROC AUC ────────────────────────────────────────────────
    roc_auc_str = ""
    if final_probs is not None:
        try:
            if len(present) == 2:
                auc_val = roc_auc_score(true_binary, final_probs[:, 1])
                roc_auc_str = f"  ROC-AUC (binary)      : {auc_val:.4f}\n"
            else:
                auc_ovo = roc_auc_score(
                    y_true, final_probs, multi_class="ovo",
                    average="macro", labels=present,
                )
                roc_auc_str = f"  ROC-AUC (macro OvO)   : {auc_ovo:.4f}\n"
        except Exception:
            pass

    report = classification_report(
        y_true, final_labels, labels=present,
        target_names=cls_names, zero_division=0,
    )

    sep  = "=" * 64
    dash = "─" * 48

    summary = textwrap.dedent(f"""\
        {sep}
          TWO-STAGE BEARING FAULT PIPELINE — COMPREHENSIVE RESULTS
        {sep}

          STAGE 1 — Anomaly Detector (TransformerAE)
          {dash}
          Threshold              : {threshold:.6f}
          Samples flagged Normal : {(anomaly_preds == 0).sum()}
          Samples flagged Fault  : {(anomaly_preds == 1).sum()}
          Stage-1 Accuracy       : {ae_acc:.4f}
          Stage-1 Macro-F1       : {ae_f1:.4f}

          FALSE-POSITIVE CONTROL
          {dash}
          FPR on Normal samples  : {fpr_normal:.4f}
          FPR on OOD samples     : {fpr_ood}
          (lower = fewer spurious alarms on non-bearing / disturbance cases)

          STAGE 2 — Fault Classifier (Attention-Fusion)
          {dash}
          Input samples          : {(anomaly_preds == 1).sum()} (anomaly-flagged only)

          END-TO-END PIPELINE METRICS
          {dash}
          Accuracy               : {acc:.4f}
          Macro F1               : {f1:.4f}
          Macro Precision        : {prec:.4f}
          Macro Recall           : {rec:.4f}
        {roc_auc_str}
          Per-Class Report
          {dash}
        {report}
          ROBUSTNESS — Per Speed / Operating Condition (Folder)
          {dash}
        {speed_acc_str}

          MULTIMODAL FUSION — Ablation Study
          {dash}
        {ablation_str}

          EFFICIENCY
          {dash}
        {inf_str}
        {sep}
    """)

    print(summary)

    os.makedirs(out_dir, exist_ok=True)
    txt_path = os.path.join(out_dir, "pipeline_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write(summary)
    print(f"  [Saved] {txt_path}")

    return {
        "accuracy":    acc,    "macro_f1":   f1,
        "precision":   prec,   "recall":     rec,
        "ae_accuracy": ae_acc, "ae_f1":      ae_f1,
        "fpr_normal":  fpr_normal,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS  (12-panel master figure)
# ─────────────────────────────────────────────────────────────────────────────

def save_pipeline_plots(
    y_true: np.ndarray,
    final_labels: np.ndarray,
    anomaly_preds: np.ndarray,
    recon_errors: np.ndarray,
    threshold: float,
    label_names: Dict[int, str],
    *,
    anomaly_scores: Optional[np.ndarray] = None,
    final_probs: Optional[np.ndarray] = None,
    speed_labels: Optional[np.ndarray] = None,
    modality_ablation: Optional[Dict[str, np.ndarray]] = None,
    inference_times_ms: Optional[np.ndarray] = None,
    ood_mask: Optional[np.ndarray] = None,
    out_dir: str = ".",
) -> None:
    """
    Save the 12-panel comprehensive pipeline evaluation figure.

    Panel layout (3 rows × 4 cols)
    ────────────────────────────────────────────────────────────────────
    P1  Stage-1 CM (binary)          │ P2  Recon-error distribution
    P3  ROC curves                   │ P4  PR curves
    ────────────────────────────────────────────────────────────────────
    P5  End-to-end CM (normalised)   │ P6  Stage-1 detection rate / class
    P7  Calibration reliability diag │ P8  Robustness by folder / speed
    ────────────────────────────────────────────────────────────────────
    P9  Modality ablation study      │ P10 Inference latency histogram
    P11 OOD / FP control             │ P12 Pipeline flow summary
    ────────────────────────────────────────────────────────────────────
    """
    _style()

    if anomaly_scores is None:
        anomaly_scores = recon_errors.copy()

    present     = sorted(np.unique(y_true).tolist())
    cls_names   = [label_names.get(l, f"cls{l}") for l in present]
    true_binary = (y_true != 0).astype(int)
    normal_mask = y_true == 0
    fault_mask  = ~normal_mask

    fig = plt.figure(figsize=(24, 22), facecolor=DARK)
    fig.suptitle(
        "Two-Stage Bearing Fault Detection — Comprehensive Pipeline Evaluation",
        fontsize=15, fontweight="bold", color=TEXT, y=0.998,
    )
    gs = gridspec.GridSpec(
        3, 4, figure=fig,
        hspace=0.52, wspace=0.40,
        left=0.05, right=0.97,
        top=0.965, bottom=0.04,
    )

    # ── P1: Stage-1 Binary Confusion Matrix ──────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    cm1 = confusion_matrix(true_binary, anomaly_preds, labels=[0, 1])
    im1 = ax1.imshow(cm1, cmap=CMAP_CONF, aspect="auto")
    ax1.set_xticks([0, 1]); ax1.set_xticklabels(["Normal", "Anomaly"])
    ax1.set_yticks([0, 1]); ax1.set_yticklabels(["Normal", "Anomaly"])
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("True")
    ax1.set_title("Stage 1 — Anomaly Detector\nConfusion Matrix", fontweight="bold")
    _annotate_cm(ax1, cm1, fontsize=14)
    _colorbar(im1, ax1)
    # FPR / TPR annotation
    fpr_n_cm = cm1[0, 1] / (cm1[0, :].sum() + 1e-9)
    tpr_f_cm = cm1[1, 1] / (cm1[1, :].sum() + 1e-9)
    ax1.set_xlabel(f"Predicted   FPR={fpr_n_cm:.3f}  TPR={tpr_f_cm:.3f}", fontsize=8)

    # ── P2: Reconstruction Error Distribution ────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    for lbl, color in zip(present, CLASS_COLORS):
        mask = y_true == lbl
        name = label_names.get(lbl, f"cls{lbl}")
        ax2.hist(recon_errors[mask], bins=40, alpha=0.55,
                 color=color, label=f"{name} (n={mask.sum()})", density=True)
    ax2.axvline(threshold, color=RED, lw=2, ls="--",
                label=f"τ = {threshold:.4f}")
    ax2.set_xlabel("Reconstruction Error (MSE)")
    ax2.set_ylabel("Density")
    ax2.set_title("Stage 1 — Recon Error Distribution\nper Original Class",
                  fontweight="bold")
    ax2.legend(fontsize=7); ax2.grid(True)

    # ── P3: ROC Curves ────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    fpr_s1, tpr_s1, auc_s1 = _safe_roc(true_binary, anomaly_scores)
    ax3.plot(fpr_s1, tpr_s1, color=ACCENT, lw=2.5,
             label=f"Stage-1 AE (AUC={auc_s1:.3f})")

    if final_probs is not None:
        for idx, (lbl, color) in enumerate(zip(present, CLASS_COLORS)):
            if idx >= final_probs.shape[1]:
                break
            bin_lbl = (y_true == lbl).astype(int)
            if bin_lbl.sum() == 0:
                continue
            fpr_c, tpr_c, auc_c = _safe_roc(bin_lbl, final_probs[:, idx])
            ax3.plot(fpr_c, tpr_c, color=color, lw=1.5, alpha=0.8,
                     label=f"{cls_names[idx]} (AUC={auc_c:.3f})")
    else:
        ax3.text(0.5, 0.25, "Pass final_probs\nfor per-class OvR ROC",
                 ha="center", color=MUTED, transform=ax3.transAxes, fontsize=8)

    ax3.plot([0, 1], [0, 1], "--", color=MUTED, lw=1)
    ax3.set_xlabel("False Positive Rate"); ax3.set_ylabel("True Positive Rate")
    ax3.set_title("ROC Curves\n(Stage-1 AE + Per-Class OvR)", fontweight="bold")
    ax3.legend(fontsize=7); ax3.grid(True)

    # ── P4: Precision-Recall Curves ───────────────────────────────────────
    ax4 = fig.add_subplot(gs[0, 3])
    rec_s1, prec_s1, ap_s1 = _safe_pr(true_binary, anomaly_scores)
    ax4.plot(rec_s1, prec_s1, color=ACCENT, lw=2.5,
             label=f"Stage-1 AE (AP={ap_s1:.3f})")

    if final_probs is not None:
        for idx, (lbl, color) in enumerate(zip(present, CLASS_COLORS)):
            if idx >= final_probs.shape[1]:
                break
            bin_lbl = (y_true == lbl).astype(int)
            if bin_lbl.sum() == 0:
                continue
            rec_c, prec_c, ap_c = _safe_pr(bin_lbl, final_probs[:, idx])
            ax4.plot(rec_c, prec_c, color=color, lw=1.5, alpha=0.8,
                     label=f"{cls_names[idx]} (AP={ap_c:.3f})")
    else:
        ax4.text(0.5, 0.25, "Pass final_probs\nfor per-class PR curve",
                 ha="center", color=MUTED, transform=ax4.transAxes, fontsize=8)

    ax4.set_xlabel("Recall"); ax4.set_ylabel("Precision")
    ax4.set_title("Precision-Recall Curves\n(Stage-1 AE + Per-Class OvR)",
                  fontweight="bold")
    ax4.legend(fontsize=7); ax4.grid(True)

    # ── P5: End-to-End Confusion Matrix (normalised) ─────────────────────
    ax5 = fig.add_subplot(gs[1, 0])
    cm2      = confusion_matrix(y_true, final_labels, labels=present)
    cm2_norm = cm2.astype(float) / (cm2.sum(axis=1, keepdims=True) + 1e-9)
    im5      = ax5.imshow(cm2_norm, cmap=CMAP_CONF, aspect="auto", vmin=0, vmax=1)
    ax5.set_xticks(range(len(present)))
    ax5.set_xticklabels(cls_names, rotation=30, ha="right", fontsize=9)
    ax5.set_yticks(range(len(present)))
    ax5.set_yticklabels(cls_names, fontsize=9)
    ax5.set_xlabel("Predicted"); ax5.set_ylabel("True")
    ax5.set_title("End-to-End Pipeline\nConfusion Matrix (row-normalised %)",
                  fontweight="bold")
    _annotate_cm(ax5, cm2, fontsize=8, show_norm=True, cm_norm=cm2_norm)
    _colorbar(im5, ax5)

    # ── P6: Stage-1 Detection Rate per Class ─────────────────────────────
    ax6 = fig.add_subplot(gs[1, 1])
    detect_rates = [float(anomaly_preds[y_true == l].mean()) for l in present]
    bars6 = ax6.bar(cls_names, detect_rates,
                    color=CLASS_COLORS[:len(present)], alpha=0.85, zorder=3)
    ax6.axhline(0.5, color=MUTED, lw=1, ls="--", label="50% line")
    ax6.set_ylim(0, 1.18); ax6.set_ylabel("Fraction flagged Anomaly")
    ax6.set_title("Stage 1 — Detection Rate per Class\n"
                  "(Normal→0 ideal, Faults→1 ideal)", fontweight="bold")
    ax6.legend(fontsize=8); ax6.grid(axis="y", zorder=0)
    for bar, v in zip(bars6, detect_rates):
        ax6.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=TEXT)

    # ── P7: Calibration Reliability Diagram ──────────────────────────────
    ax7 = fig.add_subplot(gs[1, 2])
    if final_probs is not None:
        ax7.plot([0, 1], [0, 1], "--", color=MUTED, lw=1.5,
                 label="Perfect calibration")
        any_plotted = False
        for idx, (lbl, color) in enumerate(zip(present, CLASS_COLORS)):
            if idx >= final_probs.shape[1]:
                break
            bin_lbl  = (y_true == lbl).astype(int)
            prob_col = final_probs[:, idx]
            if bin_lbl.sum() < 5:
                continue
            try:
                frac_pos, mean_pred = calibration_curve(
                    bin_lbl, prob_col, n_bins=8, strategy="uniform"
                )
                ax7.plot(mean_pred, frac_pos, "o-",
                         color=color, lw=1.5, ms=4, alpha=0.85,
                         label=cls_names[idx])
                any_plotted = True
            except Exception:
                pass
        ax7.set_xlim(0, 1); ax7.set_ylim(0, 1.05)
        ax7.set_xlabel("Mean Predicted Probability")
        ax7.set_ylabel("Fraction of Positives")
        ax7.set_title("Calibration Curves\n(Reliability Diagram)", fontweight="bold")
        ax7.legend(fontsize=7); ax7.grid(True)
    else:
        _placeholder(ax7,
                     "Pass final_probs to enable\ncalibration analysis",
                     "Calibration Curves\n(Reliability Diagram)")

    # ── P8: Robustness — Per Folder / Operating Condition ─────────────────
    ax8 = fig.add_subplot(gs[1, 3])
    if speed_labels is not None:
        speeds = np.unique(speed_labels)
        sp_acc = [accuracy_score(y_true[speed_labels == s],
                                 final_labels[speed_labels == s]) for s in speeds]
        sp_f1  = [f1_score(y_true[speed_labels == s],
                           final_labels[speed_labels == s],
                           average="macro", zero_division=0) for s in speeds]
        x = np.arange(len(speeds)); w = 0.35
        ax8.bar(x - w/2, sp_acc, w, color=ACCENT, alpha=0.85, label="Accuracy",  zorder=3)
        ax8.bar(x + w/2, sp_f1,  w, color=GREEN,  alpha=0.85, label="Macro-F1",  zorder=3)
        ax8.set_xticks(x)
        ax8.set_xticklabels([f"F{s}" for s in speeds], rotation=20, ha="right")
        ax8.set_ylim(0, 1.18); ax8.set_ylabel("Score")
        ax8.set_title("Robustness — Acc & F1\nper Folder / Operating Condition",
                      fontweight="bold")
        ax8.legend(fontsize=8); ax8.grid(axis="y", zorder=0)
        for xi, (a, f) in enumerate(zip(sp_acc, sp_f1)):
            ax8.text(xi - w/2, a + 0.02, f"{a:.2f}",
                     ha="center", va="bottom", fontsize=7, color=TEXT)
            ax8.text(xi + w/2, f + 0.02, f"{f:.2f}",
                     ha="center", va="bottom", fontsize=7, color=TEXT)
    else:
        _placeholder(ax8,
                     "Pass speed_labels (folder IDs)\nfor robustness breakdown",
                     "Robustness — Acc & F1\nper Folder / Operating Condition")

    # ── P9: Modality Ablation Study ───────────────────────────────────────
    ax9 = fig.add_subplot(gs[2, 0])
    if modality_ablation:
        full_acc  = accuracy_score(y_true, final_labels)
        full_f1   = f1_score(y_true, final_labels, average="macro", zero_division=0)
        branches  = list(modality_ablation.keys())
        delta_acc = [full_acc - accuracy_score(y_true, modality_ablation[b])
                     for b in branches]
        delta_f1  = [full_f1  - f1_score(y_true, modality_ablation[b],
                                          average="macro", zero_division=0)
                     for b in branches]
        x = np.arange(len(branches)); w = 0.35
        ax9.bar(x - w/2, delta_acc, w, color=ORANGE, alpha=0.85,
                label="ΔAccuracy", zorder=3)
        ax9.bar(x + w/2, delta_f1,  w, color=PURPLE, alpha=0.85,
                label="ΔMacro-F1", zorder=3)
        ax9.axhline(0, color=MUTED, lw=1)
        ax9.set_xticks(x)
        ax9.set_xticklabels([f"w/o {b}" for b in branches],
                            rotation=15, ha="right", fontsize=9)
        ax9.set_ylabel("Performance drop (↑ = branch is more important)")
        ax9.set_title("Ablation Study\n(Contribution per Modality Branch)",
                      fontweight="bold")
        ax9.legend(fontsize=8); ax9.grid(axis="y", zorder=0)
        for xi, (da, df) in enumerate(zip(delta_acc, delta_f1)):
            ax9.text(xi - w/2, da + 0.001, f"{da:+.3f}",
                     ha="center", va="bottom", fontsize=8, color=TEXT)
            ax9.text(xi + w/2, df + 0.001, f"{df:+.3f}",
                     ha="center", va="bottom", fontsize=8, color=TEXT)
    else:
        _placeholder(ax9,
                     "Pass modality_ablation dict\nfor fusion ablation study",
                     "Ablation Study\n(Contribution per Modality Branch)")

    # ── P10: Inference Latency ────────────────────────────────────────────
    ax10 = fig.add_subplot(gs[2, 1])
    if inference_times_ms is not None and len(inference_times_ms) > 0:
        ax10.hist(inference_times_ms, bins=40, color=TEAL, alpha=0.85, zorder=3)
        for pct, ls, label in [(50, "--", "P50"), (95, "-.", "P95"), (99, ":", "P99")]:
            v = np.percentile(inference_times_ms, pct)
            ax10.axvline(v, color=ORANGE, lw=1.5, ls=ls,
                         label=f"{label}={v:.2f} ms")
        ax10.set_xlabel("Latency (ms)"); ax10.set_ylabel("Count")
        ax10.set_title(
            f"Inference Latency\n"
            f"Mean={inference_times_ms.mean():.2f} ms  "
            f"≈{1000/inference_times_ms.mean():.0f} samp/s",
            fontweight="bold",
        )
        ax10.legend(fontsize=8); ax10.grid(True, zorder=0)
    else:
        _placeholder(ax10,
                     "Pass inference_times_ms\nfor efficiency analysis",
                     "Inference Latency")

    # ── P11: OOD / False-Positive Control ────────────────────────────────
    ax11 = fig.add_subplot(gs[2, 2])
    groups = {"Normal": (normal_mask, GREEN)}
    if ood_mask is not None and ood_mask.any():
        groups["OOD / Disturbance"] = (ood_mask,              PINK)
        groups["Fault (in-dist)"]   = (fault_mask & ~ood_mask, ORANGE)
    else:
        groups["Fault"] = (fault_mask, ORANGE)

    for name, (mask, color) in groups.items():
        if mask.any():
            ax11.hist(anomaly_scores[mask], bins=40, alpha=0.55,
                      color=color, label=f"{name} (n={mask.sum()})", density=True)

    ax11.axvline(threshold, color=RED, lw=2, ls="--",
                 label=f"τ = {threshold:.4f}")

    if normal_mask.any():
        fpr_n = float(anomaly_preds[normal_mask].mean())
        ax11.text(0.97, 0.97, f"FPR(Normal) = {fpr_n:.3f}",
                  transform=ax11.transAxes, ha="right", va="top",
                  color=GREEN, fontsize=8)
    if ood_mask is not None and ood_mask.any():
        fpr_o = float(anomaly_preds[ood_mask].mean())
        ax11.text(0.97, 0.90, f"FPR(OOD)    = {fpr_o:.3f}",
                  transform=ax11.transAxes, ha="right", va="top",
                  color=PINK, fontsize=8)

    ax11.set_xlabel("Anomaly Score"); ax11.set_ylabel("Density")
    ax11.set_title("OOD & False-Positive Control\nAnomaly Score Distribution",
                   fontweight="bold")
    ax11.legend(fontsize=7); ax11.grid(True)

    # ── P12: Pipeline Flow Summary ────────────────────────────────────────
    ax12 = fig.add_subplot(gs[2, 3])
    ax12.axis("off")

    n_classified_ok = int(((y_true != 0) & (final_labels == y_true)).sum())
    per_cls_acc     = [
        accuracy_score(y_true[y_true == l], final_labels[y_true == l])
        for l in present
    ]
    e2e_acc  = accuracy_score(y_true, final_labels)
    e2e_f1   = f1_score(y_true, final_labels, average="macro", zero_division=0)
    e2e_prec = precision_score(y_true, final_labels, average="macro", zero_division=0)
    e2e_rec  = recall_score(y_true, final_labels, average="macro", zero_division=0)

    flow_text = (
        "PIPELINE FLOW\n"
        "────────────────────────────────\n"
        f"Total eval samples   : {len(y_true)}\n"
        f"  ├─ True Normal     : {int(normal_mask.sum())}\n"
        f"  └─ True Fault      : {int(fault_mask.sum())}\n\n"
        "Stage 1 — Anomaly Detector\n"
        f"  ├─ Normal (→ 0)    : {int((anomaly_preds==0).sum())}\n"
        f"  └─ Anomaly (→ S2)  : {int((anomaly_preds==1).sum())}\n\n"
        "Stage 2 — Classifier\n"
        f"  └─ Correctly typed : {n_classified_ok}\n\n"
        "End-to-End\n"
        f"  Accuracy   : {e2e_acc:.4f}\n"
        f"  Macro-F1   : {e2e_f1:.4f}\n"
        f"  Precision  : {e2e_prec:.4f}\n"
        f"  Recall     : {e2e_rec:.4f}\n\n"
        "Per-Class Accuracy\n" +
        "\n".join(
            f"  {cls_names[i]:<14}: {per_cls_acc[i]:.4f}"
            for i in range(len(present))
        )
    )

    ax12.text(0.05, 0.97, flow_text,
              transform=ax12.transAxes, fontsize=9,
              verticalalignment="top", color=TEXT,
              fontfamily="monospace",
              bbox=dict(boxstyle="round,pad=0.5", facecolor=PANEL,
                        edgecolor=BORDER, alpha=0.9))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "pipeline_results.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print(f"  [Saved] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

def run_full_evaluation(
    y_true: np.ndarray,
    final_labels: np.ndarray,
    anomaly_preds: np.ndarray,
    recon_errors: np.ndarray,
    threshold: float,
    label_names: Dict[int, str],
    *,
    anomaly_scores: Optional[np.ndarray] = None,
    final_probs: Optional[np.ndarray] = None,
    speed_labels: Optional[np.ndarray] = None,
    modality_ablation: Optional[Dict[str, np.ndarray]] = None,
    inference_times_ms: Optional[np.ndarray] = None,
    ood_mask: Optional[np.ndarray] = None,
    out_dir: str = "outputs",
) -> Dict[str, float]:
    """Single entry-point: runs evaluate_pipeline + save_pipeline_plots."""
    kwargs = dict(
        anomaly_scores=anomaly_scores,
        final_probs=final_probs,
        speed_labels=speed_labels,
        modality_ablation=modality_ablation,
        inference_times_ms=inference_times_ms,
        ood_mask=ood_mask,
        out_dir=out_dir,
    )
    metrics = evaluate_pipeline(
        y_true, final_labels, anomaly_preds,
        recon_errors, threshold, label_names, **kwargs
    )
    save_pipeline_plots(
        y_true, final_labels, anomaly_preds,
        recon_errors, threshold, label_names, **kwargs
    )
    return metrics
