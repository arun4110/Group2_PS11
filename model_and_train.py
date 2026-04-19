"""
model_and_train.py
==================
Standalone Attention-Fusion fault classifier.

When run standalone (python model_and_train.py):
  1. Train AE on train.mat Normal samples.
  2. Train classifier on 75% of test.mat fault samples.
  3. Run AE on 25% eval split to get anomaly flags.
  4. Run classifier on flagged samples.
  5. Report end-to-end metrics and save plots (full 12-panel figure).

Outputs
-------
  outputs/evaluate_performance.png  — attention, ROC, calibration, etc.
  outputs/evaluate_robustness.png   — ablation, physics consistency, latency
  outputs/pipeline_results.png      — 12-panel pipeline evaluation
  outputs/pipeline_summary.txt      — text report
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from typing import Optional

from testdataloader    import load_train_dataset, load_test_dataset, stratified_split
from anomaly_stage     import train_anomaly_detector, run_anomaly_detection
from evaluate          import run_evaluation
from pipeline_evaluate import (
    evaluate_pipeline, save_pipeline_plots,
    collect_classifier_probs, run_ablation_on_pipeline, measure_inference_times,
)

LABEL_NAMES    = {0: "Normal", 1: "Inner", 2: "Outer", 3: "Ball"}
N_CLS_FULL     = len(LABEL_NAMES)   # 4
FUSION_DIM     = 64
N_HEADS        = 4
N_MODALS       = 2   # Vib | Phys
CHECKPOINT_DIR = "checkpoints"
OUT_DIR        = "outputs"


# ---------------------------------------------------------------------------
# ENCODERS
# ---------------------------------------------------------------------------

class VibEncoder(nn.Module):
    def __init__(self, emb: int = FUSION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 7, stride=2, padding=3), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, 3, stride=2, padding=1), nn.BatchNorm1d(128), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(128, emb)

    def forward(self, x):
        return self.proj(self.net(x).squeeze(-1))


class PhysEncoder(nn.Module):
    def __init__(self, in_dim: int, emb: int = FUSION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.GELU(),
            nn.Linear(32, emb),
        )

    def forward(self, p):
        return self.net(p)


# ---------------------------------------------------------------------------
# ATTENTION FUSION
# ---------------------------------------------------------------------------

class CrossModalAttentionFusion(nn.Module):
    def __init__(self, emb: int = FUSION_DIM, n_heads: int = N_HEADS,
                 ffn_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.randn(1, N_MODALS, emb) * 0.02)
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=emb, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.last_attn_weights: Optional[torch.Tensor] = None

    def forward(self, z_vib, z_phys):
        tokens = torch.stack([z_vib, z_phys], dim=1) + self.pos_emb
        with torch.no_grad():
            _, w = self.attn_layer.self_attn(
                tokens, tokens, tokens,
                need_weights=True, average_attn_weights=True,
            )
            self.last_attn_weights = w.detach()
        attended = self.attn_layer(tokens)
        return attended.flatten(start_dim=1)


# ---------------------------------------------------------------------------
# CLASSIFIER
# ---------------------------------------------------------------------------

class Classifier(nn.Module):
    def __init__(self, phys_dim: int, n_cls: int, emb: int = FUSION_DIM):
        super().__init__()
        self.vib    = VibEncoder(emb)
        self.phys   = PhysEncoder(phys_dim, emb)
        self.fusion = CrossModalAttentionFusion(emb)
        self.head   = nn.Sequential(
            nn.LayerNorm(N_MODALS * emb),
            nn.Linear(N_MODALS * emb, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_cls),
        )

    def forward(self, x, phys):
        z_vib  = self.vib(x)
        z_phys = self.phys(phys)
        fused  = self.fusion(z_vib, z_phys)
        return self.head(fused)

    @property
    def attn_weights(self):
        return self.fusion.last_attn_weights


# ---------------------------------------------------------------------------
# LOSS FUNCTIONS
# ---------------------------------------------------------------------------

def focal_loss(logits, targets, alpha=0.25, gamma=2):
    ce = F.cross_entropy(logits, targets, reduction='none')
    pt = torch.exp(-ce)
    return (alpha * (1 - pt) ** gamma * ce).mean()


def physics_loss(logits, phys):
    probs         = F.softmax(logits, dim=1)
    defect_energy = phys[:, 7:10].sum(dim=1).clamp(0.0, 1.0)
    fault_prob    = probs[:, 1:].sum(dim=1)
    return F.mse_loss(fault_prob, defect_energy)


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def make_weighted_sampler(y: np.ndarray) -> WeightedRandomSampler:
    counts   = np.bincount(y)
    class_w  = 1.0 / np.where(counts == 0, 1.0, counts.astype(float))
    sample_w = class_w[y]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_w, dtype=torch.float),
        num_samples=len(sample_w),
        replacement=True,
    )


def remap_labels(y: np.ndarray):
    unique   = sorted(np.unique(y).tolist())
    mapping  = {int(orig): new for new, orig in enumerate(unique)}
    inv_map  = {v: k for k, v in mapping.items()}
    return np.vectorize(mapping.get)(y), mapping, inv_map


def _stratified_split_with_groups(X, PHYS, y, groups,
                                   test_size=0.25, random_state=42):
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(sss.split(X, y))
    return (
        X[train_idx],    X[test_idx],
        PHYS[train_idx], PHYS[test_idx],
        y[train_idx],    y[test_idx],
        groups[train_idx], groups[test_idx],
    )


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  Loading Data")
    print("="*60)

    print("\nLoading train.mat (for AE training)...")
    X_tr, PHYS_tr, y_tr, _ = load_train_dataset()
    print(f"  {len(y_tr)} samples | classes: {np.unique(y_tr).tolist()}")

    print("\nLoading test.mat (for classifier train/eval)...")
    X_te, PHYS_te, y_te, groups_te = load_test_dataset()
    print(f"  {len(y_te)} samples | classes: {np.unique(y_te).tolist()}")

    # ── Stage 1: Anomaly Detector ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("  Stage 1: Train Anomaly Detector on train.mat")
    print("="*60)

    ae_model, threshold = train_anomaly_detector(
        PHYS_tr, y_tr,
        checkpoint_path=os.path.join(CHECKPOINT_DIR, "anomaly_detector.pt"),
    )

    # ── Stratified 75/25 split (keep group info for robustness analysis) ──────
    print("\n" + "="*60)
    print("  Splitting test.mat 75/25 for Classifier")
    print("="*60)

    (X_train, X_eval,
     PHYS_train, PHYS_eval,
     y_train, y_eval,
     groups_train, groups_eval) = _stratified_split_with_groups(
         X_te, PHYS_te, y_te, groups_te
     )

    # ── Stage 2: Fault Classifier (train on 75% fault samples) ───────────────
    print("\n" + "="*60)
    print("  Stage 2: Train Fault Classifier on 75% of test.mat")
    print("="*60)

    fault_mask   = y_train != 0
    X_clf_tr     = X_train[fault_mask]
    P_clf_tr     = PHYS_train[fault_mask]
    y_clf_tr     = y_train[fault_mask]

    y_clf_remap, label_map, inv_map = remap_labels(y_clf_tr)
    n_cls = len(label_map)

    print(f"  Fault samples (train): {len(y_clf_tr)}")
    print(f"  Label map: {label_map}  |  n_cls: {n_cls}")

    X_t = torch.tensor(X_clf_tr).unsqueeze(1).float()
    P_t = torch.tensor(P_clf_tr).float()
    y_t = torch.tensor(y_clf_remap).long()

    sampler      = make_weighted_sampler(y_clf_remap)
    train_loader = DataLoader(TensorDataset(X_t, P_t, y_t),
                              batch_size=32, sampler=sampler)

    model     = Classifier(phys_dim=PHYS_tr.shape[1], n_cls=n_cls)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=20, eta_min=1e-5
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Classifier: n_cls={n_cls} | fusion_dim={FUSION_DIM} | "
          f"heads={N_HEADS} | params={total_params:,}")

    epoch_log = []
    for epoch in range(20):
        model.train()
        ep_loss = ep_focal = ep_phys = 0.0
        for xb, pb, yb in train_loader:
            logits = model(xb, pb)
            fl     = focal_loss(logits, yb)
            pl     = physics_loss(logits, pb)
            loss   = fl + 0.1 * pl
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss  += loss.item()
            ep_focal += fl.item()
            ep_phys  += pl.item()
        scheduler.step()
        n  = len(train_loader)
        lr = scheduler.get_last_lr()[0]
        epoch_log.append({"total": ep_loss/n, "focal": ep_focal/n,
                           "phys": ep_phys/n, "lr": lr})
        print(f"  Epoch {epoch+1:2d}/20 | loss={ep_loss/n:.4f} "
              f"(focal={ep_focal/n:.4f} phys={ep_phys/n:.4f}) | lr={lr:.2e}")

    # ── Pipeline inference on 25% eval split ─────────────────────────────────
    print("\n" + "="*60)
    print("  Pipeline Inference on 25% Eval Split")
    print("="*60)

    anomaly_preds, recon_errors = run_anomaly_detection(ae_model, PHYS_eval, threshold)
    anomaly_mask = anomaly_preds == 1

    print(f"\n  Eval samples     : {len(y_eval)}")
    print(f"  Flagged Normal   : {(~anomaly_mask).sum()}")
    print(f"  Flagged Anomaly  : {anomaly_mask.sum()}")

    # Stage 2 on anomaly-flagged samples only
    final_labels = np.zeros(len(y_eval), dtype=int)
    if anomaly_mask.sum() > 0:
        model.eval()
        X_anom = torch.tensor(X_eval[anomaly_mask]).unsqueeze(1).float()
        P_anom = torch.tensor(PHYS_eval[anomaly_mask]).float()
        all_preds = []
        with torch.no_grad():
            for i in range(0, len(X_anom), 128):
                logits = model(X_anom[i:i+128], P_anom[i:i+128])
                all_preds.append(logits.argmax(dim=1).numpy())
        remapped     = np.concatenate(all_preds)
        original     = np.array([inv_map[int(p)] for p in remapped])
        final_labels[anomaly_mask] = original

    # ── Classifier-isolation evaluation (evaluate.py) ─────────────────────────
    eval_fault_mask         = y_eval != 0
    y_eval_remap_faults, _, _ = remap_labels(y_eval[eval_fault_mask])

    X_te_t = torch.tensor(X_eval[eval_fault_mask]).unsqueeze(1).float()
    P_te_t = torch.tensor(PHYS_eval[eval_fault_mask]).float()
    y_te_t = torch.tensor(y_eval_remap_faults).long()
    test_loader = DataLoader(TensorDataset(X_te_t, P_te_t, y_te_t), batch_size=32)

    run_evaluation(
        model       = model,
        test_loader = test_loader,
        inv_map     = inv_map,
        label_names = LABEL_NAMES,
        epoch_log   = epoch_log,
        out_dir     = OUT_DIR,
    )

    # ── Rich inputs for pipeline evaluation ──────────────────────────────────
    print("\n  Collecting rich evaluation inputs (probs, ablation, latency)...")

    # (a) Normalised anomaly scores
    anomaly_scores = recon_errors / (recon_errors.max() + 1e-9)

    # (b) Softmax probability matrix (N, N_CLS_FULL) in original label space
    final_probs = collect_classifier_probs(
        model        = model,
        X_anomaly    = X_eval[anomaly_mask],
        PHYS_anomaly = PHYS_eval[anomaly_mask],
        n_total      = len(y_eval),
        anomaly_mask = anomaly_mask,
        n_cls_full   = N_CLS_FULL,
    )

    # (c) Folder IDs as operating-condition / speed labels
    speed_labels = groups_eval

    # (d) Modality ablation
    modality_ablation = run_ablation_on_pipeline(
        model        = model,
        X_eval       = X_eval,
        PHYS_eval    = PHYS_eval,
        anomaly_mask = anomaly_mask,
        inv_map      = inv_map,
    )

    # (e) End-to-end inference latency
    inference_times_ms = measure_inference_times(
        ae_model  = ae_model,
        clf_model = model,
        PHYS_eval = PHYS_eval,
        X_eval    = X_eval,
        threshold = threshold,
    )

    # ── End-to-end pipeline evaluation ───────────────────────────────────────
    print("\n" + "="*60)
    print("  End-to-End Pipeline Evaluation")
    print("="*60)

    evaluate_pipeline(
        y_true             = y_eval,
        final_labels       = final_labels,
        anomaly_preds      = anomaly_preds,
        recon_errors       = recon_errors,
        threshold          = threshold,
        label_names        = LABEL_NAMES,
        anomaly_scores     = anomaly_scores,
        final_probs        = final_probs,
        speed_labels       = speed_labels,
        modality_ablation  = modality_ablation,
        inference_times_ms = inference_times_ms,
        out_dir            = OUT_DIR,
    )

    save_pipeline_plots(
        y_true             = y_eval,
        final_labels       = final_labels,
        anomaly_preds      = anomaly_preds,
        recon_errors       = recon_errors,
        threshold          = threshold,
        label_names        = LABEL_NAMES,
        anomaly_scores     = anomaly_scores,
        final_probs        = final_probs,
        speed_labels       = speed_labels,
        modality_ablation  = modality_ablation,
        inference_times_ms = inference_times_ms,
        out_dir            = OUT_DIR,
    )

    print("\n" + "="*60)
    print("  model_and_train.py COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
