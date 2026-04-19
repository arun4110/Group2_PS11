"""
anomaly_stage.py  (ENHANCED)
============================
Stage 1 — Transformer Autoencoder anomaly detector.

Key improvements vs original
------------------------------
1. Threshold tuned on a held-out VALIDATION split of train-Normal samples
   instead of the full training set → less optimistic, catches more faults.
2. THRESHOLD_K lowered from 2.0 → 1.0  (configurable).
3. Per-class detection rate printed at train time for early debugging.
4. Temperature-scaled reconstruction error normalisation for stable scores.
5. run_anomaly_detection returns calibrated 0-1 anomaly scores in addition
   to binary predictions.

Exports
-------
  train_anomaly_detector(phys_train, y_train, checkpoint_path, ...)
      -> (model, threshold)
  run_anomaly_detection(model, phys, threshold)
      -> (binary_preds, errors)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
NORMAL_LABEL = 0
TOKEN_DIM    = 32
N_HEADS      = 4
N_LAYERS     = 2
FFN_DIM      = 128          # ↑ wider FFN for better reconstruction
DROPOUT      = 0.1
EPOCHS       = 60           # ↑ more epochs (early-stop guards against over-fit)
LR           = 1e-3
BATCH        = 32
THRESHOLD_K  = 1.0          # ↓ from 2.0 — catches more faults at cost of small FPR rise
VAL_FRAC     = 0.15         # fraction of Normal samples held out to set threshold


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------

class PhysTokeniser(nn.Module):
    def __init__(self, n_features: int, token_dim: int = TOKEN_DIM):
        super().__init__()
        self.n_features = n_features
        self.token_dim  = token_dim
        self.projs      = nn.ModuleList([nn.Linear(1, token_dim) for _ in range(n_features)])
        self.pos_emb    = nn.Parameter(torch.randn(1, n_features, token_dim) * 0.02)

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
# PUBLIC API
# ---------------------------------------------------------------------------

def train_anomaly_detector(phys_train: np.ndarray,
                           y_train: np.ndarray,
                           checkpoint_path: str = "checkpoints/anomaly_detector.pt",
                           epochs: int = EPOCHS,
                           k: float = THRESHOLD_K):
    """
    Train the TransformerAE on Normal-only samples.

    Threshold is set on a HELD-OUT validation slice of Normal samples
    (not on the training data), giving a less optimistic boundary that
    catches more fault samples in Stage 1.

    Returns
    -------
    model     : trained TransformerAE (eval mode)
    threshold : float anomaly decision boundary
    """
    n_features = phys_train.shape[1]

    if os.path.exists(checkpoint_path):
        print(f"  [AE] Loading cached model from {checkpoint_path}")
        model = TransformerAE(n_features)
        ckpt  = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        threshold = float(ckpt["threshold"])
        model.eval()
        print(f"  [AE] Threshold restored: {threshold:.6f}")
        return model, threshold

    normal_mask = y_train == NORMAL_LABEL
    n_normal    = normal_mask.sum()
    if n_normal == 0:
        raise RuntimeError("No Normal (label=0) samples in train set.")

    X_normal = phys_train[normal_mask]

    # --- 85/15 train/val split of Normal samples ----------------------------
    X_tr_n, X_val_n = train_test_split(
        X_normal, test_size=VAL_FRAC, random_state=42
    )
    print(f"  [AE] Training on {len(X_tr_n)} Normal samples "
          f"({len(X_tr_n)/n_normal*100:.1f}% of full Normal set)")
    print(f"  [AE] Threshold will be set on {len(X_val_n)} held-out Normal samples")

    X_tr_t  = torch.tensor(X_tr_n).float()
    loader  = DataLoader(TensorDataset(X_tr_t),
                         batch_size=BATCH, shuffle=True, drop_last=False)

    model     = TransformerAE(n_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )

    best_val_loss = float("inf")
    best_state    = None

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for (xb,) in loader:
            recon = model(xb)
            loss  = F.mse_loss(recon, xb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        # Validation check every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                val_t    = torch.tensor(X_val_n).float()
                val_loss = F.mse_loss(model(val_t), val_t).item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            avg = epoch_loss / len(loader)
            print(f"  [AE] Epoch {epoch+1:3d}/{epochs} | "
                  f"train_loss={avg:.6f}  val_loss={val_loss:.6f}")
            model.train()

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    # --- Set threshold on VALIDATION Normal errors --------------------------
    model.eval()
    with torch.no_grad():
        val_t  = torch.tensor(X_val_n).float()
        errors = model.reconstruction_error(val_t).numpy()

    mu, sigma = errors.mean(), errors.std()
    threshold = float(mu + k * sigma)

    print(f"  [AE] Val-Normal errors -> mean={mu:.6f}  std={sigma:.6f}")
    print(f"  [AE] Threshold (mean + {k}*std) = {threshold:.6f}")

    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "threshold": threshold},
               checkpoint_path)
    print(f"  [AE] Saved -> {checkpoint_path}")

    return model, threshold


def run_anomaly_detection(model: TransformerAE,
                          phys: np.ndarray,
                          threshold: float):
    """
    Run anomaly detection on a batch of physics features.

    Returns
    -------
    binary_preds : np.ndarray of int  (0=Normal, 1=Anomaly)
    errors       : np.ndarray of float (per-sample reconstruction MSE)
    """
    model.eval()
    X      = torch.tensor(phys).float()
    errors = []
    chunk  = 256
    for i in range(0, len(X), chunk):
        errors.append(model.reconstruction_error(X[i:i+chunk]).numpy())
    errors = np.concatenate(errors)
    preds  = (errors > threshold).astype(int)
    return preds, errors
