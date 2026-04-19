"""
evaluate.py
===========
Comprehensive evaluation for the 2-modality (Vib + Phys) attention-fusion classifier.

Figure 1 — evaluate_performance.png  (classification quality)
  [0,0] Confusion matrix (normalised %)
  [0,1] Per-class ROC curves + AUC
  [1,0] Precision-Recall curves
  [1,1] Confidence calibration (reliability diagram)
  [2,0] Per-class F1 / Precision / Recall bar chart
  [2,1] Attention-weight heatmap (fusion interpretability)

Figure 2 — evaluate_robustness.png  (robustness + efficiency)
  [0,:] Ablation study — Vib-only / Phys-only / Full (accuracy + F1)
  [1,0] Prediction-confidence histogram (Normal vs Fault)
  [1,1] Physics consistency — defect-energy vs fault probability
  [2,0] Per-class inference-time estimate
  [2,1] Training loss curve (focal + physics + total)
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from typing import Optional

import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    classification_report,
)
from sklearn.calibration import calibration_curve

# ─────────────────────────────────────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────────────────────────────────────
DARK   = "#0d1117"; PANEL  = "#161b22"; BORDER = "#30363d"
ACCENT = "#58a6ff"; GREEN  = "#3fb950"; ORANGE = "#d29922"
RED    = "#f85149"; PURPLE = "#bc8cff"; TEXT   = "#e6edf3"; MUTED  = "#8b949e"
TEAL   = "#39d0d8"; PINK   = "#f778ba"

CLASS_COLORS = [ACCENT, GREEN, ORANGE, PURPLE, RED, TEAL, PINK]
MODAL_NAMES  = ["Vib", "Phys"]

CMAP_CONF = LinearSegmentedColormap.from_list("conf", [DARK, "#1f4068", ACCENT], N=256)
CMAP_ATTN = LinearSegmentedColormap.from_list("attn", [DARK, PURPLE, "#e8b4ff"], N=256)


def _style():
    plt.rcParams.update({
        "figure.facecolor":  DARK,   "axes.facecolor":   PANEL,
        "axes.edgecolor":    BORDER, "axes.labelcolor":  TEXT,
        "axes.titlecolor":   TEXT,   "xtick.color":      MUTED,
        "ytick.color":       MUTED,  "text.color":       TEXT,
        "grid.color":        BORDER, "grid.linestyle":   "--",
        "grid.alpha":        0.5,    "font.family":      "monospace",
        "legend.facecolor":  PANEL,  "legend.edgecolor": BORDER,
        "legend.labelcolor": TEXT,   "axes.spines.top":  False,
        "axes.spines.right": False,
    })


def _title(ax, txt):
    ax.set_title(txt, fontsize=11, fontweight="bold", pad=8, color=TEXT)


# ─────────────────────────────────────────────────────────────────────────────
# DATA COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

def _collect_outputs(model, loader, device="cpu"):
    model.eval()
    all_logits, all_true, all_attn, all_phys = [], [], [], []

    with torch.no_grad():
        for xb, pb, yb in loader:
            xb, pb = xb.to(device), pb.to(device)
            logits = model(xb, pb)
            all_logits.append(logits.cpu())
            all_true.append(yb)
            all_phys.append(pb.cpu())
            if hasattr(model, "attn_weights") and model.attn_weights is not None:
                all_attn.append(model.attn_weights.cpu())

    logits = torch.cat(all_logits).numpy()
    true   = torch.cat(all_true).numpy()
    phys   = torch.cat(all_phys).numpy()
    probs  = torch.softmax(torch.tensor(logits), dim=1).numpy()
    preds  = logits.argmax(axis=1)

    attn_mean = None
    if all_attn:
        attn_mean = torch.cat(all_attn, dim=0).mean(dim=0).numpy()

    return logits, probs, preds, true, phys, attn_mean


def _ablation_outputs(model, loader, device="cpu"):
    model.eval()
    results  = {"vib_only": [], "phys_only": [], "full": []}
    true_all = []

    with torch.no_grad():
        for xb, pb, yb in loader:
            xb, pb = xb.to(device), pb.to(device)
            results["vib_only"].append(model(xb, torch.zeros_like(pb)).cpu().argmax(1))
            results["phys_only"].append(model(torch.zeros_like(xb), pb).cpu().argmax(1))
            results["full"].append(model(xb, pb).cpu().argmax(1))
            true_all.append(yb)

    true = torch.cat(true_all).numpy()
    return {k: torch.cat(v).numpy() for k, v in results.items()}, true


def _inference_time(model, loader, device="cpu", n_warmup=5):
    """Per-class median inference time in ms (CPU timing)."""
    model.eval()
    times, labels = [], []
    with torch.no_grad():
        for i, (xb, pb, yb) in enumerate(loader):
            xb, pb = xb.to(device), pb.to(device)
            t0 = time.perf_counter()
            _ = model(xb, pb)
            dt = (time.perf_counter() - t0) * 1000 / len(yb)
            if i >= n_warmup:
                times.extend([dt] * len(yb))
                labels.extend(yb.numpy().tolist())
    times  = np.array(times)
    labels = np.array(labels)
    return times, labels


# ─────────────────────────────────────────────────────────────────────────────
# INDIVIDUAL PLOT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _plot_confusion(cm_norm, cm_raw, cls_names, ax):
    im = ax.imshow(cm_norm, cmap=CMAP_CONF, vmin=0, vmax=1, aspect="auto")
    n  = len(cls_names)
    ax.set_xticks(range(n)); ax.set_xticklabels(cls_names, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(n)); ax.set_yticklabels(cls_names, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=9); ax.set_ylabel("True", fontsize=9)
    thresh = 0.5
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}\n({cm_raw[i,j]})",
                    ha="center", va="center", fontsize=8,
                    color=DARK if cm_norm[i, j] > thresh else TEXT)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _title(ax, "Confusion matrix (normalised)")


def _plot_roc(probs, true, cls_names, n_cls, ax):
    for i, name in enumerate(cls_names):
        bin_true = (true == i).astype(int)
        if bin_true.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(bin_true, probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=CLASS_COLORS[i % len(CLASS_COLORS)],
                lw=2, label=f"{name} AUC={roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.fill_between([0, 1], [0, 1], alpha=0.04, color=MUTED)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.set_xlabel("FPR", fontsize=9); ax.set_ylabel("TPR", fontsize=9)
    ax.legend(fontsize=8, loc="lower right"); ax.grid(True)
    _title(ax, "ROC curves (one-vs-rest)")


def _plot_pr(probs, true, cls_names, n_cls, ax):
    for i, name in enumerate(cls_names):
        bin_true = (true == i).astype(int)
        if bin_true.sum() == 0:
            continue
        prec, rec, _ = precision_recall_curve(bin_true, probs[:, i])
        ap = average_precision_score(bin_true, probs[:, i])
        ax.plot(rec, prec, color=CLASS_COLORS[i % len(CLASS_COLORS)],
                lw=2, label=f"{name} AP={ap:.3f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall", fontsize=9); ax.set_ylabel("Precision", fontsize=9)
    ax.legend(fontsize=8, loc="lower left"); ax.grid(True)
    _title(ax, "Precision-Recall curves")


def _plot_calibration(probs, true, cls_names, n_cls, ax):
    """Reliability diagram — one curve per class."""
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Perfect")
    for i, name in enumerate(cls_names):
        bin_true = (true == i).astype(int)
        if bin_true.sum() < 5:
            continue
        try:
            frac_pos, mean_pred = calibration_curve(bin_true, probs[:, i], n_bins=8)
            ax.plot(mean_pred, frac_pos,
                    color=CLASS_COLORS[i % len(CLASS_COLORS)],
                    lw=2, marker="o", ms=4, label=name)
        except Exception:
            pass
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.set_xlabel("Mean predicted confidence", fontsize=9)
    ax.set_ylabel("Fraction of positives", fontsize=9)
    ax.legend(fontsize=8); ax.grid(True)
    _title(ax, "Calibration (reliability diagram)")


def _plot_per_class_metrics(true, preds, cls_names, present_ids, ax):
    f1s  = f1_score(true, preds, labels=present_ids, average=None, zero_division=0)
    prec = precision_score(true, preds, labels=present_ids, average=None, zero_division=0)
    rec  = recall_score(true, preds, labels=present_ids, average=None, zero_division=0)

    x    = np.arange(len(cls_names))
    w    = 0.26
    ax.bar(x - w,   f1s,  w, label="F1",        color=ACCENT,  alpha=0.85)
    ax.bar(x,       prec, w, label="Precision",  color=GREEN,   alpha=0.85)
    ax.bar(x + w,   rec,  w, label="Recall",     color=ORANGE,  alpha=0.85)

    ax.set_xticks(x); ax.set_xticklabels(cls_names, fontsize=9)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Score", fontsize=9)
    ax.legend(fontsize=8); ax.grid(axis="y")
    _title(ax, "Per-class F1 / Precision / Recall")

    for xi, (f, p, r) in enumerate(zip(f1s, prec, rec)):
        ax.text(xi - w, f + 0.02, f"{f:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.text(xi,     p + 0.02, f"{p:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.text(xi + w, r + 0.02, f"{r:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)


def _plot_attention(attn_mean, ax):
    if attn_mean is None:
        ax.text(0.5, 0.5, "No attention data",
                ha="center", va="center", transform=ax.transAxes, color=MUTED)
        _title(ax, "Attention weights (fusion)"); return

    n  = attn_mean.shape[0]
    im = ax.imshow(attn_mean, cmap=CMAP_ATTN, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(MODAL_NAMES[:n], fontsize=10)
    ax.set_yticks(range(n)); ax.set_yticklabels(MODAL_NAMES[:n], fontsize=10)
    ax.set_xlabel("Key (attends to)", fontsize=9)
    ax.set_ylabel("Query (attending)", fontsize=9)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{attn_mean[i, j]:.3f}",
                    ha="center", va="center", fontsize=11, color="white", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _title(ax, "Attention weights (fusion interpretability)")


def _plot_ablation(true, ablation_preds, cls_names, present_ids, ax):
    modes      = ["vib_only", "phys_only", "full"]
    mode_names = ["Vib only", "Phys only", "Full fusion"]
    acc_scores = [accuracy_score(true, ablation_preds[m]) for m in modes]
    f1_scores  = [f1_score(true, ablation_preds[m], average="macro", zero_division=0) for m in modes]

    x = np.arange(len(modes))
    w = 0.35
    bars_a = ax.bar(x - w/2, acc_scores, w, label="Accuracy", color=ACCENT,  alpha=0.88)
    bars_f = ax.bar(x + w/2, f1_scores,  w, label="Macro-F1", color=PURPLE, alpha=0.88)

    ax.set_xticks(x); ax.set_xticklabels(mode_names, fontsize=10)
    ax.set_ylim(0, 1.18); ax.set_ylabel("Score", fontsize=9)
    ax.legend(fontsize=9); ax.grid(axis="y")
    _title(ax, "Ablation study — modality contribution")

    for bar, v in zip(bars_a, acc_scores):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9, color=TEXT)
    for bar, v in zip(bars_f, f1_scores):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9, color=TEXT)


def _plot_confidence_hist(probs, true, ax):
    """Max-softmax confidence split by Normal vs Fault."""
    conf        = probs.max(axis=1)
    normal_mask = (true == 0)

    ax.hist(conf[normal_mask],  bins=30, color=GREEN,  alpha=0.6,
            density=True, label=f"Normal (n={normal_mask.sum()})")
    ax.hist(conf[~normal_mask], bins=30, color=ORANGE, alpha=0.6,
            density=True, label=f"Fault  (n={(~normal_mask).sum()})")
    ax.axvline(0.5, color=RED, lw=1.5, ls="--", label="0.5 threshold")
    ax.set_xlabel("Max-softmax confidence", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.legend(fontsize=8); ax.grid(True)
    _title(ax, "Prediction confidence — Normal vs Fault")


def _plot_physics_consistency(probs, phys, true, ax):
    """
    Physics-consistency check: fault probability (P(class!=0)) vs
    normalised defect-band energy (BPFI+BPFO+BSF at indices 7,8,9).
    Points coloured by true class.
    """
    defect_energy = phys[:, 7:10].sum(axis=1).clip(0, 1)
    fault_prob    = probs[:, 1:].sum(axis=1)   # prob of any fault class

    for lbl in np.unique(true):
        mask = true == lbl
        ax.scatter(defect_energy[mask], fault_prob[mask],
                   color=CLASS_COLORS[int(lbl) % len(CLASS_COLORS)],
                   alpha=0.5, s=12, label=f"cls {int(lbl)}")

    # perfect-consistency diagonal
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls="--", label="Ideal")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Normalised defect-band energy", fontsize=9)
    ax.set_ylabel("Fault probability (model)", fontsize=9)
    ax.legend(fontsize=7, markerscale=1.5); ax.grid(True)
    _title(ax, "Physics consistency (defect energy vs fault prob)")


def _plot_inference_time(times, labels, cls_names, present_ids, ax):
    """Box-plot of per-sample inference time in ms, grouped by class."""
    data       = [times[labels == lbl] for lbl in present_ids]
    colors_bp  = [CLASS_COLORS[i % len(CLASS_COLORS)] for i in range(len(present_ids))]

    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color=DARK, lw=2))
    for patch, col in zip(bp["boxes"], colors_bp):
        patch.set_facecolor(col); patch.set_alpha(0.75)
    for element in ["whiskers", "caps", "fliers"]:
        for item in bp[element]:
            item.set_color(MUTED)

    ax.set_xticklabels(cls_names, fontsize=9)
    ax.set_ylabel("ms / sample", fontsize=9)
    ax.grid(axis="y")
    _title(ax, "Inference time per class (ms/sample)")


def _plot_training_curve(epoch_log, ax):
    epochs = range(1, len(epoch_log) + 1)
    ax.plot(epochs, [e["total"] for e in epoch_log],
            color=ACCENT,  lw=2.5, label="Total loss")
    ax.plot(epochs, [e["focal"] for e in epoch_log],
            color=ORANGE,  lw=1.5, ls="--", label="Focal loss")
    ax.plot(epochs, [e["phys"]  for e in epoch_log],
            color=GREEN,   lw=1.5, ls=":",  label="Physics loss")
    ax.set_xlabel("Epoch", fontsize=9); ax.set_ylabel("Loss", fontsize=9)
    ax.legend(fontsize=8); ax.grid(True)
    _title(ax, "Training loss curve")


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(model, test_loader, inv_map, label_names,
                   epoch_log=None, out_dir=".", device="cpu"):
    _style()
    os.makedirs(out_dir, exist_ok=True)

    # ── collect ──────────────────────────────────────────────────────────────
    logits, probs, preds, true, phys, attn_mean = _collect_outputs(
        model, test_loader, device
    )
    ablation_preds, _ = _ablation_outputs(model, test_loader, device)
    inf_times, inf_labels = _inference_time(model, test_loader, device)

    present_ids = sorted(np.unique(true).tolist())
    cls_names   = [label_names.get(inv_map.get(i, i), f"cls{i}") for i in present_ids]
    n_cls       = len(present_ids)

    cm_raw  = confusion_matrix(true, preds, labels=present_ids)
    cm_norm = cm_raw.astype(float) / (cm_raw.sum(axis=1, keepdims=True) + 1e-9)

    overall = {
        "Accuracy":  accuracy_score(true, preds),
        "Macro-F1":  f1_score(true, preds, average="macro", zero_division=0),
        "Precision": precision_score(true, preds, average="macro", zero_division=0),
        "Recall":    recall_score(true, preds, average="macro", zero_division=0),
    }

    print("\n" + "="*55)
    print("  CLASSIFIER EVALUATION RESULTS")
    print("="*55)
    for k, v in overall.items():
        print(f"  {k:<12}: {v:.4f}")
    print()
    print(classification_report(true, preds, labels=present_ids,
                                target_names=cls_names, zero_division=0))

    # ── FIGURE 1: Classification quality ─────────────────────────────────────
    fig1 = plt.figure(figsize=(18, 20), facecolor=DARK)
    fig1.suptitle("Classifier Evaluation — Classification Performance",
                  fontsize=14, fontweight="bold", color=TEXT, y=0.995)
    gs1 = gridspec.GridSpec(3, 2, figure=fig1,
                            hspace=0.55, wspace=0.38,
                            left=0.07, right=0.96, top=0.96, bottom=0.04)

    _plot_confusion(cm_norm, cm_raw, cls_names,                      fig1.add_subplot(gs1[0, 0]))
    _plot_roc(probs, true, cls_names, n_cls,                          fig1.add_subplot(gs1[0, 1]))
    _plot_pr(probs, true, cls_names, n_cls,                           fig1.add_subplot(gs1[1, 0]))
    _plot_calibration(probs, true, cls_names, n_cls,                  fig1.add_subplot(gs1[1, 1]))
    _plot_per_class_metrics(true, preds, cls_names, present_ids,      fig1.add_subplot(gs1[2, 0]))
    _plot_attention(attn_mean,                                         fig1.add_subplot(gs1[2, 1]))

    path1 = os.path.join(out_dir, "evaluate_performance.png")
    fig1.savefig(path1, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(fig1)
    print(f"[Saved] {path1}")

    # ── FIGURE 2: Robustness + efficiency ────────────────────────────────────
    fig2 = plt.figure(figsize=(18, 20), facecolor=DARK)
    fig2.suptitle("Classifier Evaluation — Robustness, Fusion & Efficiency",
                  fontsize=14, fontweight="bold", color=TEXT, y=0.995)
    gs2 = gridspec.GridSpec(3, 2, figure=fig2,
                            hspace=0.55, wspace=0.38,
                            left=0.07, right=0.96, top=0.96, bottom=0.04)

    _plot_ablation(true, ablation_preds, cls_names, present_ids,      fig2.add_subplot(gs2[0, :]))
    _plot_confidence_hist(probs, true,                                 fig2.add_subplot(gs2[1, 0]))
    _plot_physics_consistency(probs, phys, true,                       fig2.add_subplot(gs2[1, 1]))
    _plot_inference_time(inf_times, inf_labels, cls_names, present_ids,fig2.add_subplot(gs2[2, 0]))

    if epoch_log:
        _plot_training_curve(epoch_log,                                fig2.add_subplot(gs2[2, 1]))
    else:
        ax_empty = fig2.add_subplot(gs2[2, 1])
        ax_empty.text(0.5, 0.5, "No training log", ha="center", va="center",
                      transform=ax_empty.transAxes, color=MUTED)
        _title(ax_empty, "Training loss curve")

    path2 = os.path.join(out_dir, "evaluate_robustness.png")
    fig2.savefig(path2, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(fig2)
    print(f"[Saved] {path2}")

    return overall