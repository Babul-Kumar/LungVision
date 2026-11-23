"""
Tasks C, D, E, G — Comprehensive Validation & Calibration Analysis Script
Processes NIH validation cohort, NIH test cohort, and CheXpert external validation cohort.
Generates THRESHOLD_CALIBRATION_COMPARISON.csv and data for reports.
"""

import pathlib
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score
)

# 1. Load NIH Validation Data
val_path = pathlib.Path("research/chexpert_nih_eval/nih_validation_predictions.csv")
df_val = pd.read_csv(val_path)
print(f"Loaded NIH validation cohort: {len(df_val)} rows, {df_val['patient_id'].nunique()} unique patients")

# Phase 7 Thresholds
OPERATING_POINTS = {
    "F1_OPTIMAL": {
        "Cardiomegaly": 0.87,
        "Edema": 0.94,
        "Consolidation": 0.79,
        "Pneumonia": 0.55,
        "Atelectasis": 0.67,
        "Pneumothorax": 0.77
    },
    "BALANCED_YOUDEN": {
        "Cardiomegaly": 0.3750,
        "Edema": 0.0790,
        "Consolidation": 0.3162,
        "Pneumonia": 0.1126,
        "Atelectasis": 0.4114,
        "Pneumothorax": 0.2410
    }
}

DISEASES = ["Cardiomegaly", "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax"]

def compute_ece(y_true, y_prob, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (y_prob >= bin_boundaries[i]) & (y_prob < bin_boundaries[i+1])
        if in_bin.sum() > 0:
            bin_acc = y_true[in_bin].mean()
            bin_conf = y_prob[in_bin].mean()
            bin_weight = in_bin.sum() / len(y_prob)
            ece += bin_weight * abs(bin_acc - bin_conf)
    return ece

# Compute comparison metrics on validation set
comparison_rows = []

for disease in DISEASES:
    y_true = df_val[f"true_{disease}"].values.astype(int)
    y_prob = df_val[f"prob_{disease}"].values
    
    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    ece = compute_ece(y_true, y_prob)
    pos_count = int(y_true.sum())
    neg_count = int(len(y_true) - pos_count)
    prev = float(pos_count / len(y_true))
    
    for op_name, thresh_dict in OPERATING_POINTS.items():
        tau = thresh_dict[disease]
        y_pred = (y_prob >= tau).astype(int)
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
        fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
        
        comparison_rows.append({
            "disease": disease,
            "operating_point": op_name,
            "threshold": tau,
            "total_samples": len(y_true),
            "positive_count": pos_count,
            "negative_count": neg_count,
            "prevalence": round(prev, 6),
            "auroc": round(auroc, 6),
            "auprc": round(auprc, 6),
            "brier_score": round(brier, 6),
            "ece": round(ece, 6),
            "sensitivity_recall": round(sens, 6),
            "specificity": round(spec, 6),
            "precision": round(prec, 6),
            "f1_score": round(f1, 6),
            "fpr": round(fpr, 6),
            "fnr": round(fnr, 6),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn)
        })

df_comp = pd.DataFrame(comparison_rows)
out_csv = pathlib.Path("THRESHOLD_CALIBRATION_COMPARISON.csv")
df_comp.to_csv(out_csv, index=False)
print(f"Saved {out_csv} ({len(df_comp)} rows)")

# Save copy to brain artifact dir as well
artifact_dir = pathlib.Path(r"C:\Users\babul\.gemini\antigravity\brain\1cb9b634-9616-469f-b24e-9f4214f4e37c")
if artifact_dir.exists():
    df_comp.to_csv(artifact_dir / "THRESHOLD_CALIBRATION_COMPARISON.csv", index=False)
    print(f"Copied to artifact dir: {artifact_dir / 'THRESHOLD_CALIBRATION_COMPARISON.csv'}")

# Display Cardiomegaly comparison
print("\nCARDIOMEGALY OPERATING POINT COMPARISON ON NIH VALIDATION:")
print(df_comp[df_comp["disease"] == "Cardiomegaly"][["operating_point", "threshold", "sensitivity_recall", "specificity", "precision", "f1_score", "tp", "fp", "tn", "fn"]].to_string())

# Multilabel Pairwise Correlation
prob_cols = [f"prob_{d}" for d in DISEASES]
corr_matrix = df_val[prob_cols].corr()
corr_matrix.columns = DISEASES
corr_matrix.index = DISEASES
print("\nPAIRWISE PREDICTION PROBABILITY CORRELATIONS (NIH VAL):")
print(corr_matrix.round(4).to_string())

# External CheXpert validation reproduction
chex_path = pathlib.Path("research/chexpert_nih_eval/chexpert_external_predictions.csv")
if chex_path.exists():
    df_chex = pd.read_csv(chex_path)
    print(f"\nLoaded CheXpert external predictions: {len(df_chex)} rows")
    print(df_chex.columns.tolist()[:10])
