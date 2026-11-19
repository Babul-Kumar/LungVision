"""
LungVision AI — Phase 8 Subgroup, Calibration, and Error Analysis Engine.

Performs:
1. Subgroup robustness analysis:
   - AP vs PA View Position
   - Patient Gender (M vs F)
   - Patient Age cohorts (<=40, 41-60, >60)
   - Follow-up frequency (Single vs Multiple)
2. Detailed Per-Disease Error Analysis:
   - Extract false_positives.csv and false_negatives.csv with clinical metadata
   - Confusion matrices and score distributions
3. Calibration Audit:
   - Brier scores, 10-bin reliability tables, Expected Calibration Error (ECE)
"""

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABELS = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
]

LOCKED_THRESHOLDS = {
    "Cardiomegaly": 0.87,
    "Edema": 0.94,
    "Consolidation": 0.79,
    "Pneumonia": 0.55,
    "Atelectasis": 0.67,
    "Pneumothorax": 0.77
}

OUTPUT_DIR = Path("research/phase8_independent_audit")
OUTPUT_METRICS = OUTPUT_DIR / "metrics"
OUTPUT_ERRORS = OUTPUT_DIR / "error_analysis"
OUTPUT_METRICS.mkdir(parents=True, exist_ok=True)
OUTPUT_ERRORS.mkdir(parents=True, exist_ok=True)


def compute_ece(y_true, y_prob, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bin_stats = []

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (y_prob >= lo) & ((y_prob < hi) if b < n_bins - 1 else (y_prob <= hi))
        bin_count = int(mask.sum())
        if bin_count > 0:
            bin_acc = float(y_true[mask].mean())
            bin_conf = float(y_prob[mask].mean())
            bin_error = abs(bin_acc - bin_conf)
            ece += (bin_count / n) * bin_error
            bin_stats.append({
                "bin": b,
                "bin_range": f"[{lo:.2f}, {hi:.2f}]",
                "count": bin_count,
                "mean_confidence": round(bin_conf, 6),
                "empirical_accuracy": round(bin_acc, 6),
                "calibration_gap": round(bin_error, 6)
            })
        else:
            bin_stats.append({
                "bin": b,
                "bin_range": f"[{lo:.2f}, {hi:.2f}]",
                "count": 0,
                "mean_confidence": 0.0,
                "empirical_accuracy": 0.0,
                "calibration_gap": 0.0
            })
    return round(float(ece), 6), bin_stats


def main():
    test_path = "research/phase8_independent_audit/predictions/baseline_test_predictions.csv"
    manifest_path = "research/phase7_recovery/lungvision_phase7/manifests/nih_phase7_split_manifest.csv"

    print("Loading test predictions and split manifest...")
    df_test = pd.read_csv(test_path)
    df_manifest = pd.read_csv(manifest_path)

    # Extract base image index
    df_test["Image Index"] = df_test["image_path"].apply(os.path.basename)

    # Merge with clinical metadata
    meta_cols = ["Image Index", "Patient Age", "Patient Gender", "View Position", "Follow-up #"]
    merged = pd.merge(df_test, df_manifest[meta_cols], on="Image Index", how="left")
    print(f"Merged cohort: {len(merged)} records.")

    # -------------------------------------------------------------
    # 1. PER-DISEASE ERROR ANALYSIS
    # -------------------------------------------------------------
    print("Generating per-disease error analysis...")
    fp_records = []
    fn_records = []
    per_disease_rows = []

    for label in LABELS:
        yt = merged[f"true_{label}"].to_numpy()
        yp = merged[f"prob_{label}"].to_numpy()
        th = LOCKED_THRESHOLDS[label]
        ypred = (yp >= th).astype(int)

        auc = roc_auc_score(yt, yp) if len(np.unique(yt)) == 2 else np.nan
        auprc = average_precision_score(yt, yp) if yt.sum() > 0 else np.nan
        brier = brier_score_loss(yt, yp)
        tn, fp, fn, tp = confusion_matrix(yt, ypred, labels=[0, 1]).ravel()
        prec = precision_score(yt, ypred, zero_division=0)
        rec = recall_score(yt, ypred, zero_division=0)
        f1 = f1_score(yt, ypred, zero_division=0)
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan

        per_disease_rows.append({
            "disease": label,
            "threshold": th,
            "positive_count": int(yt.sum()),
            "negative_count": int((1 - yt).sum()),
            "auroc": round(float(auc), 6),
            "auprc": round(float(auprc), 6),
            "brier_score": round(float(brier), 6),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": round(float(prec), 6),
            "recall_sensitivity": round(float(rec), 6),
            "specificity": round(float(spec), 6),
            "f1": round(float(f1), 6)
        })

        # False Positives: yt == 0, ypred == 1
        fp_mask = (yt == 0) & (ypred == 1)
        sub_fp = merged.loc[fp_mask, ["Image Index", "patient_id", "Patient Age", "Patient Gender", "View Position"]].copy()
        sub_fp["disease"] = label
        sub_fp["predicted_probability"] = yp[fp_mask]
        sub_fp["threshold"] = th
        sub_fp["margin_over_threshold"] = sub_fp["predicted_probability"] - th
        sub_fp["error_type"] = "FALSE_POSITIVE"
        fp_records.append(sub_fp)

        # False Negatives: yt == 1, ypred == 0
        fn_mask = (yt == 1) & (ypred == 0)
        sub_fn = merged.loc[fn_mask, ["Image Index", "patient_id", "Patient Age", "Patient Gender", "View Position"]].copy()
        sub_fn["disease"] = label
        sub_fn["predicted_probability"] = yp[fn_mask]
        sub_fn["threshold"] = th
        sub_fn["margin_below_threshold"] = th - sub_fn["predicted_probability"]
        sub_fn["error_type"] = "FALSE_NEGATIVE"
        fn_records.append(sub_fn)

    per_disease_df = pd.DataFrame(per_disease_rows)
    per_disease_csv = OUTPUT_METRICS / "per_disease_metrics.csv"
    per_disease_df.to_csv(per_disease_csv, index=False)
    print(f"Saved per-disease metrics to: {per_disease_csv}")

    all_fp = pd.concat(fp_records, ignore_index=True).sort_values("margin_over_threshold", ascending=False)
    fp_csv = OUTPUT_ERRORS / "false_positives.csv"
    all_fp.to_csv(fp_csv, index=False)
    print(f"Saved {len(all_fp)} false positive records to: {fp_csv}")

    all_fn = pd.concat(fn_records, ignore_index=True).sort_values("margin_below_threshold", ascending=False)
    fn_csv = OUTPUT_ERRORS / "false_negatives.csv"
    all_fn.to_csv(fn_csv, index=False)
    print(f"Saved {len(all_fn)} false negative records to: {fn_csv}")

    # -------------------------------------------------------------
    # 2. CALIBRATION AUDIT
    # -------------------------------------------------------------
    print("Computing calibration metrics and ECE...")
    cal_rows = []
    for label in LABELS:
        yt = merged[f"true_{label}"].to_numpy()
        yp = merged[f"prob_{label}"].to_numpy()
        brier = brier_score_loss(yt, yp)
        ece, bins = compute_ece(yt, yp, n_bins=10)

        for b in bins:
            cal_rows.append({
                "disease": label,
                "overall_brier": round(float(brier), 6),
                "overall_ece": ece,
                **b
            })

    cal_df = pd.DataFrame(cal_rows)
    cal_csv = OUTPUT_METRICS / "calibration_metrics.csv"
    cal_df.to_csv(cal_csv, index=False)
    print(f"Saved calibration audit to: {cal_csv}")

    # -------------------------------------------------------------
    # 3. SUBGROUP AUDIT
    # -------------------------------------------------------------
    print("Computing subgroup performance metrics...")
    # Define subgroup slices
    subgroups = {}

    # View Position
    subgroups["View: PA"] = merged["View Position"] == "PA"
    subgroups["View: AP"] = merged["View Position"] == "AP"

    # Gender
    subgroups["Gender: Male"] = merged["Patient Gender"] == "M"
    subgroups["Gender: Female"] = merged["Patient Gender"] == "F"

    # Age Cohorts
    subgroups["Age: <= 40"] = merged["Patient Age"] <= 40
    subgroups["Age: 41 - 60"] = (merged["Patient Age"] > 40) & (merged["Patient Age"] <= 60)
    subgroups["Age: > 60"] = merged["Patient Age"] > 60

    # Image Frequency
    subgroups["Follow-up: Single Radiograph"] = merged["Follow-up #"] == 0
    subgroups["Follow-up: Longitudinal Multiple"] = merged["Follow-up #"] > 0

    subgroup_rows = []
    for s_name, s_mask in subgroups.items():
        s_df = merged[s_mask]
        s_count = len(s_df)
        if s_count == 0:
            continue

        macro_auc = []
        macro_auprc = []
        macro_f1 = []

        for label in LABELS:
            yt = s_df[f"true_{label}"].to_numpy()
            yp = s_df[f"prob_{label}"].to_numpy()
            th = LOCKED_THRESHOLDS[label]
            ypred = (yp >= th).astype(int)

            pos_cnt = int(yt.sum())
            neg_cnt = int((1 - yt).sum())

            if len(np.unique(yt)) == 2:
                auc = roc_auc_score(yt, yp)
                auprc = average_precision_score(yt, yp)
            else:
                auc = np.nan
                auprc = np.nan

            tn, fp, fn, tp = confusion_matrix(yt, ypred, labels=[0, 1]).ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            f1 = f1_score(yt, ypred, zero_division=0)

            if not np.isnan(auc):
                macro_auc.append(auc)
            if not np.isnan(auprc):
                macro_auprc.append(auprc)
            macro_f1.append(f1)

            subgroup_rows.append({
                "subgroup": s_name,
                "disease": label,
                "sample_size": s_count,
                "positive_count": pos_cnt,
                "negative_count": neg_cnt,
                "prevalence_pct": round(pos_cnt / s_count * 100.0, 3),
                "auroc": round(float(auc), 6) if not np.isnan(auc) else "UNDEFINED",
                "auprc": round(float(auprc), 6) if not np.isnan(auprc) else "UNDEFINED",
                "sensitivity": round(float(sens), 6),
                "specificity": round(float(spec), 6),
                "f1": round(float(f1), 6),
                "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)
            })

        # Macro row for subgroup
        subgroup_rows.append({
            "subgroup": s_name,
            "disease": "MACRO_AVERAGE",
            "sample_size": s_count,
            "positive_count": -1,
            "negative_count": -1,
            "prevalence_pct": -1,
            "auroc": round(float(np.mean(macro_auc)), 6) if macro_auc else "UNDEFINED",
            "auprc": round(float(np.mean(macro_auprc)), 6) if macro_auprc else "UNDEFINED",
            "sensitivity": -1,
            "specificity": -1,
            "f1": round(float(np.mean(macro_f1)), 6),
            "tp": -1, "fp": -1, "tn": -1, "fn": -1
        })

    subgroup_df = pd.DataFrame(subgroup_rows)
    subgroup_csv = OUTPUT_METRICS / "subgroup_metrics.csv"
    subgroup_df.to_csv(subgroup_csv, index=False)
    print(f"Saved subgroup audit to: {subgroup_csv}")


if __name__ == "__main__":
    main()
