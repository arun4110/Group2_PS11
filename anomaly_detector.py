"""
anomaly_detector.py
===================
Standalone Transformer Autoencoder anomaly detector.

Training protocol (standalone mode)
-------------------------------------
  TRAIN  : ALL Normal (label=0) samples from  train.mat  (load_train_dataset).
  DETECT : ALL samples from  test.mat          (load_test_dataset).

This file can be run independently:
    python anomaly_detector.py

It is also imported by anomaly_stage.py for use inside the full pipeline.

Outputs
-------
  outputs/anomaly_results.png  — 5-panel plot
  Console: Accuracy, F1, Precision, Recall, FPR, per-class detection rate
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    confusion_matrix, accuracy_score, f1_score,
    precision_score, recall_score, roc_curve, auc,
)

from testdataloader import load_train_dataset, load_test_dataset

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
LABEL_NAMES  = {0: "Normal", 1: "Inner", 2: "Outer", 3: "Ball"}
NORMAL_LABEL = 0

TOKEN_DIM   = 32
N_HEADS     = 4
N_LAYERS    = 2
FFN_DIM     = 64
DROPOUT     = 0.1
EPOCHS      = 40
LR          = 1e-3
BATCH       = 32
THRESHOLD_K = 2.0

# ---------------------------------------------------------------------------
# PALETTE
# ---------------------------------------------------------------------------
DARK   = "#0d1117"; PANEL  = "#161b22"; BORDER = "#30363d"
ACCENT = "#58a6ff"; GREEN  = "#3fb950"; ORANGE = "#d29922"
RED    = "#f85149"; PURPLE = "#bc8cff"; TEXT   = "#e6edf3"; MUTED  = "#8b949e"

CMAP_CONF    = LinearSegmentedColormap.from_list("conf", [DARK, "#1f4068", ACCENT], N=256)
CLASS_COLORS = {0: GREEN, 1: ORANGE, 2: RED, 3: PURPLE}


def _style():
    plt.rcParams.update({
        "figure.facecolor": DARK,  "axes.facecolor":  PANEL,
        "axes.edgecolor":   BORDER,"axes.labelcolor": TEXT,
        "axes.titlecolor":  TEXT,  "xtick.color":     MUTED,
        "ytick.color":      MUTED, "text.color":      TEXT,
        "grid.color":       BORDER,"grid.linestyle":  "--",
        "grid.alpha":       0.5,   "font.family":     "monospace",
        "legend.facecolor": PANEL, "legend.edgecolor":BORDER,
        "legend.labelcolor":TEXT,
    })


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------

class PhysTokeniser(nn.Module):
    def __init__(self, n_features: int, token_dim: int = TOKEN_DIM):
        super().__init__()
        self.n_features = n_features
        self.token_dim  = token_dim
        self.projs   = nn.ModuleList([nn.Linear(1, token_dim) for _ in range(n_features)])
        self.pos_emb = nn.Parameter(torch.randn(1, n_features, token_dim) * 0.02)

    def forward(self, x):
        tokens = torch.stack(
            [self.projs[i](x[:, i:i+1]) for i in range(self.n_features)], dim=1
        )
        return tokens + self.pos_emb


class TransformerAE(nn.Module):
    def __init__(self, n_features: int, token_dim: int = TOKEN_DIM,
                 n_heads: int = N_HEADS, n_layers: int = N_LAYERS,
                 ffn_dim: int = FFN_DIM, dropout: float = DROPOUT):
        super().__init__()
        self.n_features = n_features
        self.token_dim  = token_dim
        self.tokeniser  = PhysTokeniser(n_features, token_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        self.bottleneck = nn.Sequential(
            nn.Linear(token_dim, token_dim // 2),
            nn.GELU(),
            nn.Linear(token_dim // 2, token_dim),
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=token_dim, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.decoder   = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.query_emb = nn.Parameter(torch.randn(1, n_features, token_dim) * 0.02)
        self.out_head  = nn.Linear(token_dim, 1)

    def encode(self, x):
        tokens  = self.tokeniser(x)
        encoded = self.encoder(tokens)
        pooled  = encoded.mean(dim=1, keepdim=True)
        return self.bottleneck(pooled)

    def decode(self, latent, batch_size):
        queries = self.query_emb.expand(batch_size, -1, -1)
        decoded = self.decoder(queries, latent)
        return self.out_head(decoded).squeeze(-1)

    def forward(self, x):
        latent = self.encode(x)
        return self.decode(latent, x.size(0))

    def reconstruction_error(self, x):
        with torch.no_grad():
            recon = self.forward(x)
        return F.mse_loss(recon, x, reduction='none').mean(dim=1)


# ---------------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------------

def train_autoencoder(model: TransformerAE,
                      phys_train: np.ndarray,
                      y_train: np.ndarray,
                      epochs: int = EPOCHS) -> list:
    """
    Train the AE on Normal-only samples from train.mat.
    Returns epoch loss log.
    """
    normal_mask = y_train == NORMAL_LABEL
    n_normal    = normal_mask.sum()
    print(f"\n  Training AE on {n_normal} Normal samples from train.mat "
          f"({n_normal / len(y_train) * 100:.1f}% of train set)")

    X_normal  = torch.tensor(phys_train[normal_mask]).float()
    loader    = DataLoader(TensorDataset(X_normal),
                           batch_size=BATCH, shuffle=True, drop_last=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    epoch_log = []
    model.train()
    for epoch in range(epochs):
        ep_loss = 0.0
        for (xb,) in loader:
            recon = model(xb)
            loss  = F.mse_loss(recon, xb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item()
        scheduler.step()
        avg = ep_loss / len(loader)
        epoch_log.append(avg)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | loss={avg:.6f}")

    return epoch_log


def compute_threshold(model: TransformerAE,
                      phys_train: np.ndarray,
                      y_train: np.ndarray,
                      k: float = THRESHOLD_K):
    normal_mask = y_train == NORMAL_LABEL
    X_normal    = torch.tensor(phys_train[normal_mask]).float()
    model.eval()
    with torch.no_grad():
        errors = model.reconstruction_error(X_normal).numpy()
    mu    = errors.mean()
    sigma = errors.std()
    threshold = float(mu + k * sigma)
    print(f"\n  Train-Normal errors -> mean={mu:.6f}  std={sigma:.6f}")
    print(f"  Threshold (mean + {k}*std) = {threshold:.6f}")
    return threshold, mu, sigma


def detect(model: TransformerAE,
           phys: np.ndarray,
           threshold: float):
    model.eval()
    X      = torch.tensor(phys).float()
    errors = []
    for i in range(0, len(X), 256):
        errors.append(model.reconstruction_error(X[i:i+256]).numpy())
    errors = np.concatenate(errors)
    preds  = (errors > threshold).astype(int)
    return preds, errors


# ---------------------------------------------------------------------------
# PLOTS
# ---------------------------------------------------------------------------

def _ax_title(ax, t):
    ax.set_title(t, fontsize=11, fontweight="bold", pad=8)


def plot_confusion(cm_bin, ax):
    im = ax.imshow(cm_bin, cmap=CMAP_CONF, aspect="auto")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Anomaly"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Anomaly"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    _ax_title(ax, "Stage 1 Confusion Matrix\n(Normal vs Anomaly)")
    thresh = cm_bin.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_bin[i, j]), ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color=DARK if cm_bin[i, j] > thresh else TEXT)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_error_distribution(errors, true_labels, threshold, unique_labels, ax):
    for lbl in unique_labels:
        mask  = true_labels == lbl
        name  = LABEL_NAMES.get(lbl, f"cls{lbl}")
        color = CLASS_COLORS.get(lbl, ACCENT)
        ax.hist(errors[mask], bins=40, alpha=0.55, color=color,
                label=f"{name} (n={mask.sum()})", density=True)
    ax.axvline(threshold, color=RED, lw=2, ls="--",
               label=f"Threshold={threshold:.4f}")
    ax.set_xlabel("Reconstruction Error (MSE)")
    ax.set_ylabel("Density")
    _ax_title(ax, "Reconstruction Error Distribution per Class\n(test.mat)")
    ax.legend(fontsize=8); ax.grid(True)


def plot_roc(errors, true_binary, ax):
    fpr, tpr, _ = roc_curve(true_binary, errors)
    roc_auc     = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=ACCENT, lw=2.5, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Random")
    ax.fill_between(fpr, tpr, alpha=0.08, color=ACCENT)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    _ax_title(ax, "ROC Curve (Anomaly Detection)")
    ax.legend(fontsize=10); ax.grid(True)


def plot_detection_rate(preds_binary, true_labels, unique_labels, ax):
    class_names  = [LABEL_NAMES.get(l, f"cls{l}") for l in unique_labels]
    detect_rates = []
    bar_colors   = []
    for lbl in unique_labels:
        mask = true_labels == lbl
        detect_rates.append(preds_binary[mask].mean())
        bar_colors.append(GREEN if lbl == NORMAL_LABEL else CLASS_COLORS.get(lbl, ACCENT))
    bars = ax.bar(class_names, detect_rates, color=bar_colors, alpha=0.85, zorder=3)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--", label="50% line")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Fraction flagged as Anomaly")
    _ax_title(ax, "Detection Rate per Class\n(want 0 for Normal, 1 for faults)")
    ax.grid(axis="y", zorder=0); ax.legend(fontsize=8)
    for bar, v in zip(bars, detect_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                f"{v:.2f}", ha="center", va="bottom", fontsize=10, color=TEXT)


def plot_training_curve(epoch_log, ax):
    ax.plot(range(1, len(epoch_log) + 1), epoch_log,
            color=ACCENT, lw=2, label="Recon Loss (Normal only)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    _ax_title(ax, "AE Training Curve\n(train.mat Normal samples)")
    ax.legend(fontsize=9); ax.grid(True)


def save_plots(cm_bin, errors, true_labels, true_binary,
               preds_binary, unique_labels, threshold,
               epoch_log, out_dir="outputs"):
    _style()
    fig = plt.figure(figsize=(18, 20), facecolor=DARK)
    fig.suptitle("Bearing Anomaly Detector — Transformer Autoencoder",
                 fontsize=15, fontweight="bold", color=TEXT, y=0.998)
    gs = gridspec.GridSpec(3, 2, figure=fig,
                           hspace=0.48, wspace=0.35,
                           left=0.07, right=0.96,
                           top=0.96, bottom=0.04)
    plot_confusion(cm_bin, fig.add_subplot(gs[0, 0]))
    plot_roc(errors, true_binary, fig.add_subplot(gs[0, 1]))
    plot_error_distribution(errors, true_labels, threshold,
                             unique_labels, fig.add_subplot(gs[1, :]))
    plot_detection_rate(preds_binary, true_labels,
                        unique_labels, fig.add_subplot(gs[2, 0]))
    plot_training_curve(epoch_log, fig.add_subplot(gs[2, 1]))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "anomaly_results.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close(fig)
    print(f"\n[Saved] {path}")


# ---------------------------------------------------------------------------
# CONSOLE METRICS
# ---------------------------------------------------------------------------

def print_metrics(true_binary, preds_binary, errors, threshold,
                  true_labels, unique_labels):
    print("\n" + "=" * 60)
    print("  ANOMALY DETECTION RESULTS  (test.mat — full set)")
    print("=" * 60)
    print(f"  Threshold used         : {threshold:.6f}")
    print(f"  Samples evaluated      : {len(true_binary)}")
    print(f"  True Normal  (label=0) : {(true_binary == 0).sum()}")
    print(f"  True Anomaly (label>=1): {(true_binary == 1).sum()}")
    print()

    metrics = {
        "Accuracy":   accuracy_score(true_binary, preds_binary),
        "F1 (macro)": f1_score(true_binary, preds_binary, average="macro", zero_division=0),
        "Precision":  precision_score(true_binary, preds_binary, zero_division=0),
        "Recall":     recall_score(true_binary, preds_binary, zero_division=0),
    }
    for k, v in metrics.items():
        print(f"  {k:<16}: {v:.4f}")

    cm = confusion_matrix(true_binary, preds_binary)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn + 1e-9)
        fnr = fn / (fn + tp + 1e-9)
        print(f"\n  TP (fault caught)     : {tp}")
        print(f"  FP (normal->alarm)    : {fp}")
        print(f"  FN (fault missed)     : {fn}")
        print(f"  TN (normal OK)        : {tn}")
        print(f"  FPR (false alarm)     : {fpr:.4f}")
        print(f"  FNR (miss rate)       : {fnr:.4f}")

    print("\n  Detection rate per class:")
    for lbl in unique_labels:
        mask = true_labels == lbl
        rate = preds_binary[mask].mean()
        name = LABEL_NAMES.get(lbl, f"cls{lbl}")
        tag  = "want ~0" if lbl == NORMAL_LABEL else "want ~1"
        print(f"    {name:<10}: {rate:.3f}   ({tag})")
    print("=" * 60)


# ---------------------------------------------------------------------------
# MAIN (standalone run)
# ---------------------------------------------------------------------------

def main():
    print("\n" + "="*60)
    print("  Standalone Anomaly Detector")
    print("="*60)

    # Load train.mat -> train AE
    print("\nLoading train.mat ...")
    X_tr, PHYS_tr, y_tr, _ = load_train_dataset()
    print(f"  {len(y_tr)} samples | classes: {np.unique(y_tr).tolist()}")

    # Load test.mat -> evaluate
    print("\nLoading test.mat ...")
    X_te, PHYS_te, y_te, _ = load_test_dataset()
    print(f"  {len(y_te)} samples | classes: {np.unique(y_te).tolist()}")

    n_features   = PHYS_tr.shape[1]
    total_params = sum(p.numel() for p in TransformerAE(n_features).parameters()
                       if p.requires_grad)
    print(f"\n  Physics features : {n_features}")
    print(f"  Token dim        : {TOKEN_DIM} | Heads: {N_HEADS} | Layers: {N_LAYERS}")
    print(f"  Parameters       : {total_params:,}")

    model     = TransformerAE(n_features)
    epoch_log = train_autoencoder(model, PHYS_tr, y_tr)
    threshold, mu, sigma = compute_threshold(model, PHYS_tr, y_tr, k=THRESHOLD_K)

    print(f"\n  Running detection on {len(y_te)} test.mat samples...")
    preds_binary, errors = detect(model, PHYS_te, threshold)

    true_binary   = (y_te != NORMAL_LABEL).astype(int)
    unique_labels = sorted(np.unique(y_te).tolist())
    cm_bin        = confusion_matrix(true_binary, preds_binary)

    print_metrics(true_binary, preds_binary, errors, threshold,
                  y_te, unique_labels)

    save_plots(cm_bin, errors, y_te, true_binary,
               preds_binary, unique_labels, threshold,
               epoch_log, out_dir="outputs")


if __name__ == "__main__":
    main()
