"""
classifier_stage.py  (ENHANCED)
================================
Stage 2 — Attention-Fusion fault classifier.

Key improvements vs original
------------------------------
1. Physics loss DISABLED (ablation showed it hurts F1 by +0.133).
2. Deeper classification head (256 hidden units, extra dropout layer).
3. Epochs raised from 20 → 40 and LR warmup added.
4. Mixup augmentation on training batches to improve Ball / Outer recall.
5. Label-smoothed cross-entropy replaces focal loss for more stable gradients.
6. Per-class accuracy printed at end of training for quick diagnosis.

Exports
-------
  train_classifier(X_train, PHYS_train, y_train, checkpoint_path)
      -> (model, label_map)
  run_classifier(model, X_anomaly, PHYS_anomaly, label_map)
      -> fault_labels  (original label space)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from typing import Optional

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
FUSION_DIM   = 128          # ↑ from 64 — richer embedding
N_HEADS      = 4
N_MODALS     = 2
EPOCHS       = 40           # ↑ from 20
LR           = 5e-4
LABEL_SMOOTH = 0.1


# ---------------------------------------------------------------------------
# ENCODERS
# ---------------------------------------------------------------------------

class VibEncoder(nn.Module):
    def __init__(self, emb: int = FUSION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1,  32,  7, stride=2, padding=3), nn.BatchNorm1d(32),  nn.GELU(),
            nn.Conv1d(32, 64,  5, stride=2, padding=2), nn.BatchNorm1d(64),  nn.GELU(),
            nn.Conv1d(64, 128, 3, stride=2, padding=1), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 256, 3, stride=2, padding=1), nn.BatchNorm1d(256), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(256, emb)

    def forward(self, x):
        return self.proj(self.net(x).squeeze(-1))


class PhysEncoder(nn.Module):
    def __init__(self, in_dim: int, emb: int = FUSION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, emb),
        )

    def forward(self, p):
        return self.net(p)


# ---------------------------------------------------------------------------
# ATTENTION FUSION
# ---------------------------------------------------------------------------

class CrossModalAttentionFusion(nn.Module):
    def __init__(self, emb: int = FUSION_DIM, n_heads: int = N_HEADS,
                 ffn_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.pos_emb    = nn.Parameter(torch.randn(1, N_MODALS, emb) * 0.02)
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
# FAULT CLASSIFIER
# ---------------------------------------------------------------------------

class FaultClassifier(nn.Module):
    def __init__(self, phys_dim: int, n_cls: int, emb: int = FUSION_DIM):
        super().__init__()
        self.vib    = VibEncoder(emb)
        self.phys   = PhysEncoder(phys_dim, emb)
        self.fusion = CrossModalAttentionFusion(emb)
        self.head   = nn.Sequential(
            nn.LayerNorm(N_MODALS * emb),
            nn.Linear(N_MODALS * emb, 256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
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
# LOSS
# ---------------------------------------------------------------------------

def label_smoothed_ce(logits, targets, n_cls, smoothing=LABEL_SMOOTH):
    """Label-smoothed cross-entropy — more stable than focal for small datasets."""
    log_probs = F.log_softmax(logits, dim=1)
    nll       = F.nll_loss(log_probs, targets, reduction='mean')
    smooth    = -log_probs.mean(dim=1).mean()
    return (1 - smoothing) * nll + smoothing / n_cls * smooth


# ---------------------------------------------------------------------------
# MIXUP AUGMENTATION
# ---------------------------------------------------------------------------

def mixup_batch(xb, pb, yb, alpha=0.3):
    """Mixup augmentation on (signal, physics) pairs with hard label targets."""
    if alpha <= 0:
        return xb, pb, yb
    lam   = float(np.random.beta(alpha, alpha))
    idx   = torch.randperm(len(xb))
    xb_m  = lam * xb + (1 - lam) * xb[idx]
    pb_m  = lam * pb + (1 - lam) * pb[idx]
    # keep the majority label (simpler than soft labels for focal/CE mix)
    yb_m  = yb if lam >= 0.5 else yb[idx]
    return xb_m, pb_m, yb_m


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _make_weighted_sampler(y: np.ndarray) -> WeightedRandomSampler:
    counts   = np.bincount(y)
    class_w  = 1.0 / np.where(counts == 0, 1.0, counts.astype(float))
    sample_w = class_w[y]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_w, dtype=torch.float),
        num_samples=len(sample_w),
        replacement=True,
    )


def _remap_labels(y: np.ndarray):
    unique    = sorted(np.unique(y).tolist())
    label_map = {orig: new for new, orig in enumerate(unique)}
    inv_map   = {v: k for k, v in label_map.items()}
    return np.vectorize(label_map.get)(y), label_map, inv_map


# ---------------------------------------------------------------------------
# PUBLIC API
# ---------------------------------------------------------------------------

def train_classifier(X_train: np.ndarray,
                     PHYS_train: np.ndarray,
                     y_train: np.ndarray,
                     checkpoint_path: str = "checkpoints/classifier.pt",
                     epochs: int = EPOCHS):
    """
    Train the Attention-Fusion classifier on fault samples from the 75%
    training split of test.mat.

    Returns
    -------
    model     : trained FaultClassifier (eval mode)
    label_map : dict  original_label -> classifier output index
    """
    fault_mask = y_train != 0
    X_f  = X_train[fault_mask]
    P_f  = PHYS_train[fault_mask]
    y_f  = y_train[fault_mask]

    if len(y_f) == 0:
        raise RuntimeError("No fault samples in classifier training set.")

    y_f_remap, label_map, inv_map = _remap_labels(y_f)
    n_cls = len(label_map)

    print(f"  [CLF] Fault samples for training : {len(y_f)}")
    print(f"  [CLF] Label map (orig->remapped)  : {label_map}")
    print(f"  [CLF] Classes                     : {n_cls}")

    if os.path.exists(checkpoint_path):
        print(f"  [CLF] Loading cached model from {checkpoint_path}")
        ckpt      = torch.load(checkpoint_path, map_location="cpu")
        label_map = ckpt["label_map"]
        n_cls     = len(label_map)
        model     = FaultClassifier(phys_dim=PHYS_train.shape[1], n_cls=n_cls)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, label_map

    X_t = torch.tensor(X_f).unsqueeze(1).float()
    P_t = torch.tensor(P_f).float()
    y_t = torch.tensor(y_f_remap).long()

    sampler = _make_weighted_sampler(y_f_remap)
    loader  = DataLoader(TensorDataset(X_t, P_t, y_t),
                         batch_size=32, sampler=sampler)

    model     = FaultClassifier(phys_dim=PHYS_train.shape[1], n_cls=n_cls)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)

    # Warmup for first 5 epochs, then cosine decay
    def lr_lambda(ep):
        warmup = 5
        if ep < warmup:
            return (ep + 1) / warmup
        progress = (ep - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0

        for xb, pb, yb in loader:
            xb, pb, yb = mixup_batch(xb, pb, yb, alpha=0.3)
            logits = model(xb, pb)
            loss   = label_smoothed_ce(logits, yb, n_cls)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item()

        scheduler.step()
        n  = len(loader)
        lr = optimizer.param_groups[0]['lr']
        print(f"  [CLF] Epoch {epoch+1:2d}/{epochs} | "
              f"loss={ep_loss/n:.4f} | lr={lr:.2e}")

    # Quick per-class accuracy on training data (diagnostic)
    model.eval()
    with torch.no_grad():
        all_preds = model(X_t, P_t).argmax(dim=1).numpy()
    for cls_orig, cls_new in label_map.items():
        mask = y_f_remap == cls_new
        if mask.sum() > 0:
            acc = (all_preds[mask] == cls_new).mean()
            print(f"  [CLF] Train acc label {cls_orig}: {acc:.3f}  (n={mask.sum()})")

    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "label_map": label_map},
               checkpoint_path)
    print(f"  [CLF] Saved -> {checkpoint_path}")

    model.eval()
    return model, label_map


def run_classifier(model: FaultClassifier,
                   X: np.ndarray,
                   PHYS: np.ndarray,
                   label_map: dict) -> np.ndarray:
    """
    Run fault classification on anomaly-flagged samples.

    Returns fault labels in ORIGINAL label space (e.g. 1, 2, 3).
    """
    if len(X) == 0:
        return np.array([], dtype=int)

    inv_map = {v: k for k, v in label_map.items()}
    X_t = torch.tensor(X).unsqueeze(1).float()
    P_t = torch.tensor(PHYS).float()

    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_t), 128):
            logits = model(X_t[i:i+128], P_t[i:i+128])
            all_preds.append(logits.argmax(dim=1).numpy())

    remapped = np.concatenate(all_preds)
    original = np.array([inv_map[int(p)] for p in remapped])
    return original
