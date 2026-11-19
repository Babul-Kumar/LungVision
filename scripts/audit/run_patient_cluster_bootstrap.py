"""
LungVision AI — Phase 8 Patient-Cluster Bootstrap Statistical Engine.

Computes 2,000-iteration patient-cluster bootstrap confidence intervals
(resampling by patient_id) and compares against naive image-level bootstrap.
Generates 95% CIs for AUROC, AUPRC, Sensitivity, Specificity, and F1 across
all 6 disease targets and Macro averages.
"""

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

SEED = 42
N_BOOTSTRAP = 2000
LABELS = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
]

OUTPUT_DIR = Path("research/phase8_independent_audit")
OUTPUT_METRICS = OUTPUT_DIR / "metrics"
OUTPUT_STATS = OUTPUT_DIR / "statistics"
OUTPUT_METRICS.mkdir(parents=True, exist_ok=True)
OUTPUT_STATS.mkdir(parents=True, exist_ok=True)


def compute_metrics_for_slice(y_true_dict, y_prob_dict, pred_dict):
    results = {}
    macro_auroc = []
    macro_auprc = []
    macro_f1 = []

    for label in LABELS:
        yt = y_true_dict[label]
        yp = y_prob_dict[label]
        ypred = pred_dict[label]

        # Check for degenerate single-class sample
        if len(np.unique(yt)) < 2:
            return None, f"Degenerate class for {label}"

        auc = roc_auc_score(yt, yp)
        auprc = average_precision_score(yt, yp)
        tn, fp, fn, tp = confusion_matrix(yt, ypred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = f1_score(yt, ypred, zero_division=0)

        results[f"{label}_auroc"] = auc
        results[f"{label}_auprc"] = auprc
        results[f"{label}_sensitivity"] = sens
        results[f"{label}_specificity"] = spec
        results[f"{label}_f1"] = f1

        macro_auroc.append(auc)
        macro_auprc.append(auprc)
        macro_f1.append(f1)

    results["Macro_auroc"] = np.mean(macro_auroc)
    results["Macro_auprc"] = np.mean(macro_auprc)
    results["Macro_f1"] = np.mean(macro_f1)
    return results, None


def run_bootstrap_analysis(data_path: str, cohort_name: str):
    print(f"Loading predictions from: {data_path}")
    df = pd.read_csv(data_path)
    n_images = len(df)
    unique_patients = df["patient_id"].unique()
    n_patients = len(unique_patients)
    print(f"Cohort {cohort_name}: {n_images} images, {n_patients} unique patients.")

    # Extract numpy arrays for efficiency
    y_true_dict = {lbl: df[f"true_{lbl}"].to_numpy() for lbl in LABELS}
    y_prob_dict = {lbl: df[f"prob_{lbl}"].to_numpy() for lbl in LABELS}
    
    # If pred_{lbl} not present, apply 0.5 threshold or locked thresholds
    pred_dict = {}
    for lbl in LABELS:
        if f"pred_{lbl}" in df.columns:
            pred_dict[lbl] = df[f"pred_{lbl}"].to_numpy()
        else:
            pred_dict[lbl] = (y_prob_dict[lbl] >= 0.5).astype(int)

    # Point estimates on full cohort
    point_est, _ = compute_metrics_for_slice(y_true_dict, y_prob_dict, pred_dict)
    print(f"Point estimates computed. Macro AUROC: {point_est['Macro_auroc']:.4f}")

    patient_to_indices = df.groupby("patient_id").indices

    rng = np.random.RandomState(SEED)

    # 1. Patient-Cluster Bootstrap
    print(f"Running Patient-Cluster Bootstrap ({N_BOOTSTRAP} iterations)...")
    cluster_records = []
    invalid_cluster = 0
    invalid_reasons_cluster = {}

    t0 = time.time()
    for b in range(N_BOOTSTRAP):
        sampled_p = rng.choice(unique_patients, size=n_patients, replace=True)
        sample_idx = np.concatenate([patient_to_indices[p] for p in sampled_p])

        yt_slice = {lbl: y_true_dict[lbl][sample_idx] for lbl in LABELS}
        yp_slice = {lbl: y_prob_dict[lbl][sample_idx] for lbl in LABELS}
        pred_slice = {lbl: pred_dict[lbl][sample_idx] for lbl in LABELS}

        metrics, err = compute_metrics_for_slice(yt_slice, yp_slice, pred_slice)
        if metrics is None:
            invalid_cluster += 1
            invalid_reasons_cluster[err] = invalid_reasons_cluster.get(err, 0) + 1
        else:
            cluster_records.append(metrics)

    print(f"Cluster bootstrap completed in {time.time() - t0:.2f}s. Valid: {len(cluster_records)}, Invalid: {invalid_cluster}")

    # 2. Naive Image-Level Bootstrap (for methodological comparison)
    print(f"Running Naive Image-Level Bootstrap ({N_BOOTSTRAP} iterations)...")
    image_records = []
    invalid_image = 0
    invalid_reasons_image = {}

    t0 = time.time()
    for b in range(N_BOOTSTRAP):
        sample_idx = rng.choice(n_images, size=n_images, replace=True)

        yt_slice = {lbl: y_true_dict[lbl][sample_idx] for lbl in LABELS}
        yp_slice = {lbl: y_prob_dict[lbl][sample_idx] for lbl in LABELS}
        pred_slice = {lbl: pred_dict[lbl][sample_idx] for lbl in LABELS}

        metrics, err = compute_metrics_for_slice(yt_slice, yp_slice, pred_slice)
        if metrics is None:
            invalid_image += 1
            invalid_reasons_image[err] = invalid_reasons_image.get(err, 0) + 1
        else:
            image_records.append(metrics)

    print(f"Image bootstrap completed in {time.time() - t0:.2f}s. Valid: {len(image_records)}, Invalid: {invalid_image}")

    cluster_df = pd.DataFrame(cluster_records)
    image_df = pd.DataFrame(image_records)

    # Format output table
    rows = []
    metric_keys = list(point_est.keys())

    for k in metric_keys:
        if "_" in k:
            parts = k.split("_", 1)
            target = parts[0]
            metric_name = parts[1]
        else:
            target = "Macro"
            metric_name = k

        pt = point_est[k]

        # Cluster percentiles
        c_vals = cluster_df[k].values
        c_lo = np.percentile(c_vals, 2.5)
        c_med = np.percentile(c_vals, 50.0)
        c_hi = np.percentile(c_vals, 97.5)
        c_width = c_hi - c_lo

        rows.append({
            "cohort": cohort_name,
            "method": "patient_cluster_bootstrap",
            "target": target,
            "metric": metric_name,
            "point_estimate": round(float(pt), 6),
            "ci_lower_2.5": round(float(c_lo), 6),
            "ci_median_50": round(float(c_med), 6),
            "ci_upper_97.5": round(float(c_hi), 6),
            "ci_width": round(float(c_width), 6),
            "valid_iterations": len(cluster_records),
            "invalid_iterations": invalid_cluster,
            "standard_error": round(float(np.std(c_vals)), 6)
        })

        # Image percentiles
        i_vals = image_df[k].values
        i_lo = np.percentile(i_vals, 2.5)
        i_med = np.percentile(i_vals, 50.0)
        i_hi = np.percentile(i_vals, 97.5)
        i_width = i_hi - i_lo

        rows.append({
            "cohort": cohort_name,
            "method": "naive_image_bootstrap",
            "target": target,
            "metric": metric_name,
            "point_estimate": round(float(pt), 6),
            "ci_lower_2.5": round(float(i_lo), 6),
            "ci_median_50": round(float(i_med), 6),
            "ci_upper_97.5": round(float(i_hi), 6),
            "ci_width": round(float(i_width), 6),
            "valid_iterations": len(image_records),
            "invalid_iterations": invalid_image,
            "standard_error": round(float(np.std(i_vals)), 6)
        })

    summary_df = pd.DataFrame(rows)
    return summary_df, {
        "cohort": cohort_name,
        "n_images": n_images,
        "n_patients": n_patients,
        "bootstrap_iterations": N_BOOTSTRAP,
        "random_seed": SEED,
        "cluster_valid": len(cluster_records),
        "cluster_invalid": invalid_cluster,
        "cluster_invalid_reasons": invalid_reasons_cluster,
        "image_valid": len(image_records),
        "image_invalid": invalid_image,
        "point_estimates": point_est
    }


def main():
    test_path = "research/phase8_independent_audit/predictions/baseline_test_predictions.csv"
    val_path = "research/chexpert_nih_eval/nih_validation_predictions.csv"

    all_summaries = []
    stat_summary = {}

    if Path(test_path).exists():
        df_test, meta_test = run_bootstrap_analysis(test_path, "nih_official_test_baseline_densenet121")
        all_summaries.append(df_test)
        stat_summary["baseline_test"] = meta_test

    if Path(val_path).exists():
        df_val, meta_val = run_bootstrap_analysis(val_path, "nih_validation_baseline_densenet121")
        all_summaries.append(df_val)
        stat_summary["baseline_val"] = meta_val

    if all_summaries:
        combined = pd.concat(all_summaries, ignore_index=True)
        out_csv = OUTPUT_METRICS / "bootstrap_confidence_intervals.csv"
        combined.to_csv(out_csv, index=False)
        print(f"Saved bootstrap confidence intervals to: {out_csv}")

        out_json = OUTPUT_STATS / "statistical_summary.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(stat_summary, f, indent=2)
        print(f"Saved statistical summary to: {out_json}")


if __name__ == "__main__":
    main()
