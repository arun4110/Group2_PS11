"""
inference.py
============
Run the trained two-stage pipeline on NEW data without retraining.

Usage
-----
  # Predict on a single .mat file:
  python inference.py --file path/to/your/file.mat

  # Predict on all test.mat files in the dataset (uses testdataloader):
  python inference.py --dataset

  # Override checkpoint directory:
  python inference.py --dataset --ckpt_dir my_checkpoints/

Output
------
  Prints per-sample predictions to console.
  Saves results/inference_results.csv with columns:
      sample_idx, true_label (if available), predicted_label, fault_type,
      anomaly_score, confidence

Prerequisites
-------------
  checkpoints/anomaly_detector.pt  — trained AE checkpoint
  checkpoints/classifier.pt        — trained classifier checkpoint

  Both are created automatically by running:  python main.py
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Optional: import from project files
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))

from anomaly_stage    import TransformerAE, run_anomaly_detection
from classifier_stage import FaultClassifier, run_classifier

LABEL_NAMES    = {0: "Normal", 1: "Inner", 2: "Outer", 3: "Ball"}
CHECKPOINT_DIR = "checkpoints"
OUT_DIR        = "results"


# ---------------------------------------------------------------------------
# LOAD CHECKPOINTS
# ---------------------------------------------------------------------------

def load_pipeline(ckpt_dir: str = CHECKPOINT_DIR):
    ae_path  = os.path.join(ckpt_dir, "anomaly_detector.pt")
    clf_path = os.path.join(ckpt_dir, "classifier.pt")

    if not os.path.exists(ae_path):
        raise FileNotFoundError(
            f"AE checkpoint not found at {ae_path}.\n"
            "Run  python main.py  first to train the pipeline."
        )
    if not os.path.exists(clf_path):
        raise FileNotFoundError(
            f"Classifier checkpoint not found at {clf_path}.\n"
            "Run  python main.py  first to train the pipeline."
        )

    # ── Anomaly Detector ────────────────────────────────────────────────────
    ae_ckpt   = torch.load(ae_path, map_location="cpu")
    # Infer n_features from saved state dict
    n_feat_ae = ae_ckpt["state_dict"]["tokeniser.pos_emb"].shape[1]
    ae_model  = TransformerAE(n_feat_ae)
    ae_model.load_state_dict(ae_ckpt["state_dict"])
    ae_model.eval()
    threshold = float(ae_ckpt["threshold"])
    print(f"  [Load] AE loaded | n_features={n_feat_ae} | threshold={threshold:.6f}")

    # ── Fault Classifier ────────────────────────────────────────────────────
    clf_ckpt  = torch.load(clf_path, map_location="cpu")
    label_map = clf_ckpt["label_map"]
    n_cls     = len(label_map)
    # Infer phys_dim from saved state dict
    phys_dim  = clf_ckpt["state_dict"]["phys.net.0.weight"].shape[1]
    clf_model = FaultClassifier(phys_dim=phys_dim, n_cls=n_cls)
    clf_model.load_state_dict(clf_ckpt["state_dict"])
    clf_model.eval()
    print(f"  [Load] Classifier loaded | phys_dim={phys_dim} | n_cls={n_cls} | "
          f"label_map={label_map}")

    return ae_model, clf_model, threshold, label_map


# ---------------------------------------------------------------------------
# INFERENCE FUNCTION
# ---------------------------------------------------------------------------

def predict(ae_model, clf_model, threshold, label_map,
            X: np.ndarray, PHYS: np.ndarray,
            y_true: np.ndarray = None):
    """
    Run the two-stage pipeline on preprocessed (X, PHYS) arrays.

    Parameters
    ----------
    X       : (N, signal_length)  — preprocessed vibration signals
    PHYS    : (N, n_phys_feat)    — physics feature vectors
    y_true  : (N,) optional       — ground-truth labels for accuracy reporting

    Returns
    -------
    results : list of dicts with keys:
                sample_idx, predicted_label, fault_type,
                anomaly_score, confidence, [true_label]
    """
    inv_map = {v: k for k, v in label_map.items()}

    # Stage 1 — Anomaly Detector
    anomaly_preds, recon_errors = run_anomaly_detection(ae_model, PHYS, threshold)
    anomaly_scores = recon_errors / (recon_errors.max() + 1e-9)
    anomaly_mask   = anomaly_preds == 1

    # Stage 2 — Fault Classifier on anomaly-flagged samples
    final_labels = np.zeros(len(X), dtype=int)
    confidences  = np.ones(len(X), dtype=float)   # 1.0 = "confident Normal"

    n_anomaly = anomaly_mask.sum()
    if n_anomaly > 0:
        fault_preds = run_classifier(
            clf_model, X[anomaly_mask], PHYS[anomaly_mask], label_map
        )
        final_labels[anomaly_mask] = fault_preds

        # Get softmax confidences for anomaly-flagged samples
        X_t = torch.tensor(X[anomaly_mask]).unsqueeze(1).float()
        P_t = torch.tensor(PHYS[anomaly_mask]).float()
        clf_model.eval()
        all_probs = []
        with torch.no_grad():
            for i in range(0, len(X_t), 128):
                logits = clf_model(X_t[i:i+128], P_t[i:i+128])
                all_probs.append(F.softmax(logits, dim=1).numpy())
        probs = np.concatenate(all_probs)
        confidences[anomaly_mask] = probs.max(axis=1)

    # Build result list
    results = []
    for i in range(len(X)):
        rec = {
            "sample_idx":      i,
            "predicted_label": int(final_labels[i]),
            "fault_type":      LABEL_NAMES.get(int(final_labels[i]), "Unknown"),
            "anomaly_score":   float(anomaly_scores[i]),
            "confidence":      float(confidences[i]),
        }
        if y_true is not None:
            rec["true_label"] = int(y_true[i])
        results.append(rec)

    return results, final_labels


# ---------------------------------------------------------------------------
# PRINT & SAVE
# ---------------------------------------------------------------------------

def _print_results(results, final_labels, y_true=None):
    print(f"\n{'─'*70}")
    print(f"  {'idx':>4}  {'True':>6}  {'Pred':>6}  {'Fault Type':<14}  "
          f"{'Anom Score':>10}  {'Confidence':>10}")
    print(f"{'─'*70}")
    for r in results:
        true_str = str(r.get("true_label", "?"))
        print(f"  {r['sample_idx']:>4}  {true_str:>6}  "
              f"{r['predicted_label']:>6}  {r['fault_type']:<14}  "
              f"{r['anomaly_score']:>10.4f}  {r['confidence']:>10.4f}")
    print(f"{'─'*70}")

    if y_true is not None:
        from sklearn.metrics import accuracy_score, f1_score, classification_report
        acc = accuracy_score(y_true, final_labels)
        f1  = f1_score(y_true, final_labels, average="macro", zero_division=0)
        print(f"\n  Accuracy  : {acc:.4f}")
        print(f"  Macro F1  : {f1:.4f}")
        present   = sorted(np.unique(np.concatenate([y_true, final_labels])).tolist())
        cls_names = [LABEL_NAMES.get(l, str(l)) for l in present]
        print("\n" + classification_report(
            y_true, final_labels,
            labels=present, target_names=cls_names, zero_division=0
        ))


def _save_csv(results, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "inference_results.csv")
    cols = ["sample_idx", "true_label", "predicted_label",
            "fault_type", "anomaly_score", "confidence"]
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in results:
            row = [
                str(r.get("sample_idx", "")),
                str(r.get("true_label", "")),
                str(r.get("predicted_label", "")),
                r.get("fault_type", ""),
                f"{r.get('anomaly_score', 0):.6f}",
                f"{r.get('confidence', 0):.6f}",
            ]
            f.write(",".join(row) + "\n")
    print(f"\n  [Saved] {path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run trained bearing fault pipeline on new data."
    )
    parser.add_argument(
        "--file", type=str, default=None,
        help="Path to a .mat file to predict on."
    )
    parser.add_argument(
        "--dataset", action="store_true",
        help="Run inference on the full test.mat dataset."
    )
    parser.add_argument(
        "--ckpt_dir", type=str, default=CHECKPOINT_DIR,
        help=f"Checkpoint directory (default: {CHECKPOINT_DIR})"
    )
    args = parser.parse_args()

    if not args.file and not args.dataset:
        parser.print_help()
        print("\n  ERROR: Provide --file <path.mat> or --dataset")
        sys.exit(1)

    print("\n" + "="*60)
    print("  BEARING FAULT PIPELINE — INFERENCE")
    print("="*60)

    # Load trained models
    print("\n  Loading checkpoints ...")
    ae_model, clf_model, threshold, label_map = load_pipeline(args.ckpt_dir)

    # ── Option A: run on test.mat dataset ───────────────────────────────────
    if args.dataset:
        print("\n  Loading test.mat dataset ...")
        from testdataloader import load_test_dataset
        X, PHYS, y_true, _ = load_test_dataset()
        print(f"  {len(y_true)} samples loaded.")

        results, final_labels = predict(
            ae_model, clf_model, threshold, label_map,
            X, PHYS, y_true=y_true
        )
        _print_results(results, final_labels, y_true=y_true)
        _save_csv(results)

    # ── Option B: run on a single .mat file ─────────────────────────────────
    elif args.file:
        from scipy.io import loadmat
        from dataprocessor import preprocess_signal, envelope_spectrum, physics_features

        print(f"\n  Loading {args.file} ...")
        data = loadmat(args.file)
        if "DS" not in data:
            print("  ERROR: 'DS' key not found in .mat file.")
            sys.exit(1)

        ds          = data["DS"][0, 0]
        signals_raw = np.array(ds[3])
        fs          = float(np.array(ds[4]).ravel()[0])
        rpm         = float(np.array(ds[5]).ravel()[0])
        labels_raw  = np.array(ds[7]).ravel()

        X_list, PHYS_list, y_list = [], [], []
        for i in range(len(signals_raw)):
            sig, new_fs = preprocess_signal(signals_raw[i].ravel(), fs)
            if sig is None:
                continue
            freqs, spec = envelope_spectrum(sig, new_fs)
            phys = physics_features(
                sig, freqs, spec, rpm,
                bpfi_mult=5.415, bpfo_mult=3.585,
                bsf_mult=2.357, ftf_mult=0.398,
                campaign_progress=0.5,
            )
            X_list.append(sig)
            PHYS_list.append(phys)
            if len(labels_raw) > i:
                y_list.append(int(labels_raw[i]))

        X    = np.array(X_list, dtype=np.float32)
        PHYS = np.array(PHYS_list, dtype=np.float32)
        y_true_arr = np.array(y_list, dtype=int) if y_list else None

        print(f"  {len(X)} samples extracted.")
        results, final_labels = predict(
            ae_model, clf_model, threshold, label_map,
            X, PHYS, y_true=y_true_arr
        )
        _print_results(results, final_labels, y_true=y_true_arr)
        _save_csv(results)

    print("\n" + "="*60)
    print("  INFERENCE COMPLETE")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
