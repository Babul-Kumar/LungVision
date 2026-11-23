"""
CheXpert External Validation & Cardiomegaly Error Deep-Dive Script
"""

import pathlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

# 1. CheXpert External Validation
chex_path = pathlib.Path("research/chexpert_nih_eval/chexpert_external_predictions.csv")
df_chex = pd.read_csv(chex_path)
print(f"Loaded CheXpert: {len(df_chex)} rows, columns: {df_chex.columns.tolist()}")

DISEASES = ["Cardiomegaly", "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax"]

np.random.seed(42)

print("\nCHEXPERT EXTERNAL VALIDATION (N=202):")
for d in DISEASES:
    y_true = df_chex[f"true_{d}"].values
    # Filter valid (non-NaN)
    mask = ~np.isnan(y_true)
    y_t = y_true[mask].astype(int)
    y_p = df_chex[f"prob_{d}"].values[mask]
    
    pos_cnt = int(y_t.sum())
    neg_cnt = int(len(y_t) - pos_cnt)
    
    auroc = roc_auc_score(y_t, y_p)
    auprc = average_precision_score(y_t, y_p)
    
    # Bootstrap 95% CI
    boot_aurocs = []
    for _ in range(1000):
        idx = np.random.choice(len(y_t), size=len(y_t), replace=True)
        if len(np.unique(y_t[idx])) < 2:
            continue
        boot_aurocs.append(roc_auc_score(y_t[idx], y_p[idx]))
    
    ci_low = np.percentile(boot_aurocs, 2.5) if boot_aurocs else np.nan
    ci_high = np.percentile(boot_aurocs, 97.5) if boot_aurocs else np.nan
    
    print(f"{d:15s}: Pos={pos_cnt:3d}, Neg={neg_cnt:3d}, AUROC={auroc:.4f} [95% CI: {ci_low:.4f} - {ci_high:.4f}], AUPRC={auprc:.4f}")

# 2. Cardiomegaly False Negatives Deep-Dive on NIH Test and Validation
val_path = pathlib.Path("research/chexpert_nih_eval/nih_validation_predictions.csv")
df_val = pd.read_csv(val_path)

# Cardiomegaly false negatives under F1-optimal (threshold 0.87)
fn_val = df_val[(df_val["true_Cardiomegaly"] == 1.0) & (df_val["prob_Cardiomegaly"] < 0.87)]
print(f"\nNIH Validation Cardiomegaly False Negatives: {len(fn_val)} out of {int(df_val['true_Cardiomegaly'].sum())} positives")
print(f"FN Probability stats: Min={fn_val['prob_Cardiomegaly'].min():.4f}, Max={fn_val['prob_Cardiomegaly'].max():.4f}, "
      f"Mean={fn_val['prob_Cardiomegaly'].mean():.4f}, Median={fn_val['prob_Cardiomegaly'].median():.4f}")

# Co-occurring diseases in Cardiomegaly FNs
for other in ["Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax"]:
    co_occur_true = (fn_val[f"true_{other}"] == 1.0).sum()
    co_occur_pred = (fn_val[f"prob_{other}"] >= 0.50).sum()
    print(f"  Co-occurring {other:15s}: True={co_occur_true:3d} ({co_occur_true/len(fn_val)*100:.1f}%), "
          f"Pred>=0.5={co_occur_pred:3d} ({co_occur_pred/len(fn_val)*100:.1f}%)")

# How many FNs fall in [0.70, 0.87)? (Near the reported 0.7268 case)
near_miss = fn_val[(fn_val["prob_Cardiomegaly"] >= 0.70) & (fn_val["prob_Cardiomegaly"] < 0.87)]
print(f"\nFNs with prob in [0.70, 0.87) (near boundary): {len(near_miss)} cases ({len(near_miss)/len(fn_val)*100:.1f}% of FNs)")

# How many TRUE NEGATIVES fall in [0.70, 0.87)?
tn_val = df_val[(df_val["true_Cardiomegaly"] == 0.0)]
fp_near_boundary = tn_val[(tn_val["prob_Cardiomegaly"] >= 0.70) & (tn_val["prob_Cardiomegaly"] < 0.87)]
print(f"True Negatives with prob in [0.70, 0.87): {len(fp_near_boundary)} cases")
print(f"In range [0.70, 0.87), Positive Predictive Value would be: {len(near_miss)} / ({len(near_miss)} + {len(fp_near_boundary)}) = "
      f"{len(near_miss) / (len(near_miss) + len(fp_near_boundary)) * 100:.2f}%")
