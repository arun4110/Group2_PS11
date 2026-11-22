"""
main.py
=======
Full Two-Stage Bearing Fault Detection Pipeline
===============================================


Data Flow
---------

  train.mat  (all folders 1,2,3,4,5,6,7,11)
      |
      v
  Stage 1 Training: TransformerAE
      - Trains on Normal (label=0) samples ONLY
      - Computes threshold from train-Normal reconstruction errors
      - Checkpoint: checkpoints/anomaly_detector.pt

  test.mat  (all folders 1,2,3,4,5,6,7,11)
      |
      +-----> Stage 1 Evaluation (full test set, all samples)
      |           - Binary prediction: Normal / Anomaly
      |
      +-----> Stratified 75/25 split
                  |
                  +-- 75% -> Stage 2 Training: FaultClassifier
                  |       - Trains on fault samples (label != 0) only
                  |       - Checkpoint: checkpoints/classifier.pt
                  |
                  +-- 25% -> Stage 2 Evaluation
                          - Only anomaly-flagged samples enter Stage 2
                          - Normal-flagged samples -> label = 0 directly
                          - Saves: outputs/pipeline_results.png

Label Mapping
-------------
  0 = Normal   (no fault, assigned by Stage 1)
  1 = Inner race fault
  2 = Outer race fault
  3 = Ball fault
"""

import os
import numpy as np

from testdataloader    import load_train_dataset, load_test_dataset, stratified_split
from anomaly_stage     import train_anomaly_detector, run_anomaly_detection
from classifier_stage  import train_classifier, run_classifier
from pipeline_evaluate import (
    evaluate_pipeline, save_pipeline_plots,
    collect_classifier_probs, run_ablation_on_pipeline, measure_inference_times,
)

CHECKPOINT_DIR = "checkpoints"
OUT_DIR        = "outputs"
LABEL_NAMES    = {0: "Normal", 1: "Inner", 2: "Outer", 3: "Ball"}
N_CLS_FULL     = len(LABEL_NAMES)   # 4  (including Normal)


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    # =========================================================================
    # STAGE 0 — Load Data
    # =========================================================================
    print("\n" + "="*60)
    print("  STAGE 0 : Loading Data")
    print("="*60)

    print("\n[1/2] Loading train.mat (for Anomaly Detector training)...")
    X_tr, PHYS_tr, y_tr, groups_tr = load_train_dataset()
    print(f"  -> {len(y_tr)} samples | classes: {np.unique(y_tr).tolist()}")

    print("\n[2/2] Loading test.mat (for AE eval + Classifier train/eval)...")
    X_te, PHYS_te, y_te, groups_te = load_test_dataset()
    print(f"  -> {len(y_te)} samples | classes: {np.unique(y_te).tolist()}")

    # =========================================================================
    # STAGE 1 — Anomaly Detector
    # =========================================================================
    print("\n" + "="*60)
    print("  STAGE 1 : Anomaly Detection (TransformerAE)")
    print("="*60)

    ae_model, threshold = train_anomaly_detector(
        PHYS_tr, y_tr,
        checkpoint_path=os.path.join(CHECKPOINT_DIR, "anomaly_detector.pt"),
    )

    print(f"\n  Running anomaly detection on {len(y_te)} test.mat samples...")
    anomaly_preds_full, recon_errors_full = run_anomaly_detection(
        ae_model, PHYS_te, threshold
    )
    print(f"  Flagged as Normal  : {(anomaly_preds_full == 0).sum()}")
    print(f"  Flagged as Anomaly : {(anomaly_preds_full == 1).sum()}")

    # =========================================================================
    # STAGE 2 — Fault Classifier
    # =========================================================================
    print("\n" + "="*60)
    print("  STAGE 2 : Fault Classification (Attention-Fusion)")
    print("="*60)

    print("\n  Splitting test.mat 75/25 for classifier training/evaluation...")
    (X_clf_train, X_clf_eval,
     PHYS_clf_train, PHYS_clf_eval,
     y_clf_train, y_clf_eval,
     groups_clf_train, groups_clf_eval) = _stratified_split_with_groups(
         X_te, PHYS_te, y_te, groups_te
     )

    clf_model, label_map = train_classifier(
        X_clf_train, PHYS_clf_train, y_clf_train,
        checkpoint_path=os.path.join(CHECKPOINT_DIR, "classifier.pt"),
    )
    inv_map = {v: k for k, v in label_map.items()}

    # =========================================================================
    # PIPELINE INFERENCE on the 25% eval split
    # =========================================================================
    print("\n" + "="*60)
    print("  PIPELINE INFERENCE : 25% Eval Split")
    print("="*60)

    anomaly_preds_eval, recon_errors_eval = run_anomaly_detection(
        ae_model, PHYS_clf_eval, threshold
    )
    anomaly_mask = anomaly_preds_eval == 1
    normal_mask  = ~anomaly_mask

    print(f"\n  Eval samples total     : {len(y_clf_eval)}")
    print(f"  Flagged Normal  (->0)  : {normal_mask.sum()}")
    print(f"  Flagged Anomaly (->clf): {anomaly_mask.sum()}")

    # Assign final labels
    final_labels = np.zeros(len(y_clf_eval), dtype=int)
    if anomaly_mask.sum() > 0:
        fault_preds = run_classifier(
            clf_model,
            X_clf_eval[anomaly_mask],
            PHYS_clf_eval[anomaly_mask],
            label_map,
        )
        final_labels[anomaly_mask] = fault_preds
    else:
        print("  [INFO] No anomalies detected — all assigned label 0.")

    # =========================================================================
    # RICH INPUTS for full evaluation figures
    # =========================================================================
    print("\n  Collecting rich evaluation inputs (probs, ablation, latency)...")

    # (a) Normalised anomaly scores (0-1)
    anomaly_scores = recon_errors_eval / (recon_errors_eval.max() + 1e-9)

    # (b) Softmax probability matrix — shape (N, N_CLS_FULL)
    final_probs = collect_classifier_probs(
        model        = clf_model,
        X_anomaly    = X_clf_eval[anomaly_mask],
        PHYS_anomaly = PHYS_clf_eval[anomaly_mask],
        n_total      = len(y_clf_eval),
        anomaly_mask = anomaly_mask,
        n_cls_full   = N_CLS_FULL,
    )

    # (c) Speed / operating-condition labels — use folder ID (groups_clf_eval)
    speed_labels = groups_clf_eval

    # (d) Modality ablation — pipeline-level predictions with each branch zeroed
    modality_ablation = run_ablation_on_pipeline(
        model        = clf_model,
        X_eval       = X_clf_eval,
        PHYS_eval    = PHYS_clf_eval,
        anomaly_mask = anomaly_mask,
        inv_map      = inv_map,
    )

    # (e) Per-sample end-to-end inference latency
    inference_times_ms = measure_inference_times(
        ae_model  = ae_model,
        clf_model = clf_model,
        PHYS_eval = PHYS_clf_eval,
        X_eval    = X_clf_eval,
        threshold = threshold,
    )

    # =========================================================================
    # EVALUATION & SAVING
    # =========================================================================
    print("\n" + "="*60)
    print("  STAGE 3 : Pipeline Evaluation")
    print("="*60)

    metrics = evaluate_pipeline(
        y_true             = y_clf_eval,
        final_labels       = final_labels,
        anomaly_preds      = anomaly_preds_eval,
        recon_errors       = recon_errors_eval,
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
        y_true             = y_clf_eval,
        final_labels       = final_labels,
        anomaly_preds      = anomaly_preds_eval,
        recon_errors       = recon_errors_eval,
        threshold          = threshold,
        label_names        = LABEL_NAMES,
        anomaly_scores     = anomaly_scores,
        final_probs        = final_probs,
        speed_labels       = speed_labels,
        modality_ablation  = modality_ablation,
        inference_times_ms = inference_times_ms,
        out_dir            = OUT_DIR,
    )

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print("="*60)
    print(f"  AE trained on     : {len(y_tr)} train.mat samples")
    print(f"  AE evaluated on   : {len(y_te)} test.mat samples (full set)")
    print(f"  CLF trained on    : {len(y_clf_train)} samples (75% of test.mat)")
    print(f"  CLF evaluated on  : {len(y_clf_eval)} samples (25% of test.mat)")
    print(f"  Overall Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Macro F1          : {metrics['macro_f1']:.4f}")
    print(f"  Outputs saved to  : {OUT_DIR}/")
    print("="*60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# HELPER — stratified split that also returns group arrays
# ─────────────────────────────────────────────────────────────────────────────

def _stratified_split_with_groups(X, PHYS, y, groups, test_size=0.25,
                                   random_state=42):
    """
    Same as testdataloader.stratified_split but also returns the group
    arrays for both halves so we can use folder IDs as speed_labels.
    """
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


if __name__ == "__main__":
    main()
