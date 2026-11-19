"""
LungVision AI — Phase 8 Official NIH Test Set Evaluation Script.

This script executes the one-time, immutable evaluation of the frozen Phase 7
MultiScaleDenseNet121 model on the official NIH ChestX-ray14 test cohort (25,596 images, 2,797 patients).

Execution Environment: Kaggle / GPU workstation with access to NIH ChestX-ray14 image directory.
Requirements:
- Checkpoint: models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth (SHA-256: 7dc735ee...)
- Manifest: research/phase7_recovery/lungvision_phase7/manifests/nih_phase7_split_manifest.csv
- Operating Point: Operating Point A (Validation F1-Optimal, locked)
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


EXPECTED_CHECKPOINT_SHA256 = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
EXPECTED_SPLIT_SHA256 = "ca0d2ed9efe6c4a2b479b25d5c10e762bdffcda1eeaf5672fcca499e6ddb7a09"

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

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# =============================================================================
# ARCHITECTURE (EXACT PHASE 7 MULTISCALEDENSENET121)
# =============================================================================

class MultiScaleDenseNet121(nn.Module):
    def __init__(self, pretrained=False, dropout=0.25):
        super().__init__()
        base = models.densenet121(weights=None)
        f = base.features
        self.stem = nn.Sequential(f.conv0, f.norm0, f.relu0, f.pool0)
        self.block1 = f.denseblock1
        self.trans1 = f.transition1
        self.block2 = f.denseblock2
        self.trans2 = f.transition2
        self.block3 = f.denseblock3
        self.trans3 = f.transition3
        self.block4 = f.denseblock4
        self.final_norm = f.norm5

        self.lat2 = nn.Conv2d(256, 128, kernel_size=1)
        self.lat3 = nn.Conv2d(512, 128, kernel_size=1)
        self.lat4 = nn.Conv2d(1024, 128, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(128 * 3, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([
            nn.Linear(512, 1) for _ in LABELS
        ])

    def forward(self, x):
        x = self.stem(x)
        p2 = self.block1(x)
        x = self.trans1(p2)
        p3 = self.block2(x)
        x = self.trans2(p3)
        p4 = self.block3(x)
        x = self.trans3(p4)
        x = self.block4(x)
        x = self.final_norm(x)

        target_size = p2.shape[-2:]
        l2 = self.lat2(p2)
        l3 = F.interpolate(self.lat3(p3), size=target_size, mode="bilinear", align_corners=False)
        l4 = F.interpolate(self.lat4(p4), size=target_size, mode="bilinear", align_corners=False)

        fused = self.fuse(torch.cat([l2, l3, l4], dim=1))
        pooled = torch.cat([self.avg_pool(fused), self.max_pool(fused)], dim=1).flatten(1)
        pooled = self.dropout(pooled)
        return torch.cat([head(pooled) for head in self.heads], dim=1)


# =============================================================================
# DATASET & PREPROCESSING
# =============================================================================

def build_direct_transform(size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])


class NIHDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, image_root: Path):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.image_root = image_root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row["Image Index"]
        # Support relative or absolute paths
        img_path = Path(row["image_path"])
        if not img_path.exists():
            img_path = self.image_root / img_name

        with Image.open(img_path) as im:
            img = im.convert("RGB")
            tensor = self.transform(img)

        target = torch.tensor(row[LABELS].to_numpy(dtype=np.float32), dtype=torch.float32)
        return tensor, target, row["patient_id"], img_name


# =============================================================================
# PATIENT-CLUSTER BOOTSTRAP ENGINE
# =============================================================================

def patient_cluster_bootstrap(
    df_preds: pd.DataFrame,
    labels: List[str],
    n_iterations: int = 2000,
    seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    Computes patient-cluster bootstrap confidence intervals.
    Resamples unique patient IDs with replacement; all radiographs belonging to a patient
    are included together in the bootstrap replicate.
    """
    print(f"Executing Patient-Cluster Bootstrap ({n_iterations} iterations, seed={seed})...")
    rng = np.random.default_rng(seed)
    unique_patients = df_preds["patient_id"].unique()
    n_patients = len(unique_patients)

    # Group dataframe indices by patient_id for fast lookup
    patient_to_indices = df_preds.groupby("patient_id").indices

    boot_auroc = {label: [] for label in labels}
    boot_auprc = {label: [] for label in labels}
    boot_f1 = {label: [] for label in labels}
    boot_sens = {label: [] for label in labels}
    boot_spec = {label: [] for label in labels}
    boot_macro_auroc = []
    boot_macro_auprc = []

    valid_iterations = 0

    for it in range(n_iterations):
        if (it + 1) % 250 == 0:
            print(f"  Bootstrap progress: {it + 1}/{n_iterations} iterations...")

        # Resample patients with replacement
        sampled_patients = rng.choice(unique_patients, size=n_patients, replace=True)

        # Gather row indices
        sampled_indices = []
        for pid in sampled_patients:
            sampled_indices.extend(patient_to_indices[pid])

        sample_df = df_preds.iloc[sampled_indices]

        # Compute metrics across labels
        it_aurocs = []
        it_auprcs = []
        skip_sample = False

        it_metrics = {}
        for label in labels:
            y_true = sample_df[f"true_{label}"].to_numpy()
            y_prob = sample_df[f"prob_{label}"].to_numpy()
            thresh = LOCKED_THRESHOLDS[label]

            # Require both classes in bootstrap sample
            if len(np.unique(y_true)) < 2:
                skip_sample = True
                break

            auc = roc_auc_score(y_true, y_prob)
            prc = average_precision_score(y_true, y_prob)
            y_pred = (y_prob >= thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            it_metrics[label] = {"auroc": auc, "auprc": prc, "f1": f1, "sens": sens, "spec": spec}
            it_aurocs.append(auc)
            it_auprcs.append(prc)

        if skip_sample:
            continue

        valid_iterations += 1
        boot_macro_auroc.append(float(np.mean(it_aurocs)))
        boot_macro_auprc.append(float(np.mean(it_auprcs)))

        for label in labels:
            boot_auroc[label].append(it_metrics[label]["auroc"])
            boot_auprc[label].append(it_metrics[label]["auprc"])
            boot_f1[label].append(it_metrics[label]["f1"])
            boot_sens[label].append(it_metrics[label]["sens"])
            boot_spec[label].append(it_metrics[label]["spec"])

    print(f"Bootstrap complete. Valid iterations: {valid_iterations}/{n_iterations}")

    results = {
        "valid_iterations": valid_iterations,
        "macro_auroc": {
            "mean": float(np.mean(boot_macro_auroc)),
            "std": float(np.std(boot_macro_auroc)),
            "ci_lower_95": float(np.percentile(boot_macro_auroc, 2.5)),
            "ci_upper_95": float(np.percentile(boot_macro_auroc, 97.5))
        },
        "macro_auprc": {
            "mean": float(np.mean(boot_macro_auprc)),
            "std": float(np.std(boot_macro_auprc)),
            "ci_lower_95": float(np.percentile(boot_macro_auprc, 2.5)),
            "ci_upper_95": float(np.percentile(boot_macro_auprc, 97.5))
        },
        "per_disease": {}
    }

    for label in labels:
        results["per_disease"][label] = {
            "auroc": {
                "mean": float(np.mean(boot_auroc[label])),
                "ci_lower_95": float(np.percentile(boot_auroc[label], 2.5)),
                "ci_upper_95": float(np.percentile(boot_auroc[label], 97.5))
            },
            "auprc": {
                "mean": float(np.mean(boot_auprc[label])),
                "ci_lower_95": float(np.percentile(boot_auprc[label], 2.5)),
                "ci_upper_95": float(np.percentile(boot_auprc[label], 97.5))
            },
            "f1": {
                "mean": float(np.mean(boot_f1[label])),
                "ci_lower_95": float(np.percentile(boot_f1[label], 2.5)),
                "ci_upper_95": float(np.percentile(boot_f1[label], 97.5))
            },
            "sensitivity": {
                "mean": float(np.mean(boot_sens[label])),
                "ci_lower_95": float(np.percentile(boot_sens[label], 2.5)),
                "ci_upper_95": float(np.percentile(boot_sens[label], 97.5))
            },
            "specificity": {
                "mean": float(np.mean(boot_spec[label])),
                "ci_lower_95": float(np.percentile(boot_spec[label], 2.5)),
                "ci_upper_95": float(np.percentile(boot_spec[label], 97.5))
            }
        }

    return results


# =============================================================================
# MAIN AUDIT RUNNER
# =============================================================================

def run_phase8_official_test_audit(
    manifest_path: str,
    checkpoint_path: str,
    output_dir: str,
    image_root: str = "/kaggle/input/datasets/nih-chest-xrays/data",
    batch_size: int = 16,
    num_workers: int = 2
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting Phase 8 Official NIH Test Audit on device: {device}")

    # 1. SHA-256 Checkpoint Verification
    h = hashlib.sha256()
    with open(checkpoint_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    ckpt_sha = h.hexdigest()
    print(f"Checkpoint SHA-256: {ckpt_sha}")
    assert ckpt_sha == EXPECTED_CHECKPOINT_SHA256, "CHECKPOINT SHA-256 INTEGRITY FAILURE!"

    # 2. Manifest Loading & Split Verification
    print(f"Loading split manifest: {manifest_path}")
    manifest_df = pd.read_csv(manifest_path)
    test_df = manifest_df[manifest_df["split"] == "test"].copy().reset_index(drop=True)
    n_test = len(test_df)
    n_pts = test_df["patient_id"].nunique()
    print(f"Official test partition: {n_test} images, {n_pts} unique patients.")
    assert n_test == 25596, f"Expected 25596 test images, found {n_test}"
    assert n_pts == 2797, f"Expected 2797 test patients, found {n_pts}"

    # 3. Model Loading
    model = MultiScaleDenseNet121(pretrained=False, dropout=0.25)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, "STATE-DICT MISMATCH!"
    model.to(device).eval()

    # 4. Inference Execution
    transform = build_direct_transform(224)
    ds = NIHDataset(test_df, transform, Path(image_root))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    all_probs = []
    all_targets = []
    all_pids = []
    all_names = []

    print("Executing forward pass on official test cohort...")
    t0 = time.time()
    with torch.inference_mode():
        for batch_idx, (xb, yb, pids, names) in enumerate(loader):
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(yb.numpy())
            all_pids.extend(pids.tolist() if hasattr(pids, "tolist") else list(pids))
            all_names.extend(names)

            if (batch_idx + 1) % 200 == 0:
                elapsed = time.time() - t0
                print(f"  Processed {len(all_names)}/{n_test} images ({elapsed:.1f}s)...")

    probs_arr = np.concatenate(all_probs, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)

    # 5. Build Prediction Dataframe
    pred_data = {
        "image_name": all_names,
        "patient_id": all_pids
    }
    for idx, label in enumerate(LABELS):
        pred_data[f"true_{label}"] = targets_arr[:, idx].astype(int)
        pred_data[f"prob_{label}"] = probs_arr[:, idx].round(6)
        pred_data[f"pred_{label}"] = (probs_arr[:, idx] >= LOCKED_THRESHOLDS[label]).astype(int)

    df_preds = pd.DataFrame(pred_data)
    pred_csv_path = out_dir / "official_test_predictions.csv"
    df_preds.to_csv(pred_csv_path, index=False)
    print(f"Saved test predictions: {pred_csv_path}")

    # 6. Point Estimate Metrics
    metrics_rows = []
    aurocs = []
    auprcs = []
    for idx, label in enumerate(LABELS):
        yt = targets_arr[:, idx]
        yp = probs_arr[:, idx]
        thresh = LOCKED_THRESHOLDS[label]
        pred = (yp >= thresh).astype(int)

        auc = roc_auc_score(yt, yp)
        prc = average_precision_score(yt, yp)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        prec = precision_score(yt, pred, zero_division=0)
        f1 = f1_score(yt, pred, zero_division=0)
        brier = brier_score_loss(yt, yp)

        aurocs.append(auc)
        auprcs.append(prc)
        metrics_rows.append({
            "disease": label,
            "threshold": thresh,
            "auroc": round(auc, 6),
            "auprc": round(prc, 6),
            "precision": round(prec, 6),
            "sensitivity": round(sens, 6),
            "specificity": round(spec, 6),
            "f1": round(f1, 6),
            "brier_score": round(brier, 6),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn)
        })

    df_metrics = pd.DataFrame(metrics_rows)
    df_metrics.to_csv(out_dir / "per_disease_metrics.csv", index=False)

    macro_auc = float(np.mean(aurocs))
    macro_prc = float(np.mean(auprcs))
    overall_summary = {
        "macro_auroc": round(macro_auc, 6),
        "macro_auprc": round(macro_prc, 6),
        "total_test_images": n_test,
        "total_test_patients": n_pts,
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat()
    }
    pd.DataFrame([overall_summary]).to_csv(out_dir / "overall_metrics.csv", index=False)
    print(f"Test Macro AUROC: {macro_auc:.6f} | Macro AUPRC: {macro_prc:.6f}")

    # 7. Patient-Cluster Bootstrap
    boot_results = patient_cluster_bootstrap(df_preds, LABELS, n_iterations=2000, seed=42)
    with open(out_dir / "bootstrap_confidence_intervals.json", "w") as f:
        json.dump(boot_results, f, indent=2)

    print("Phase 8 Official Test Audit successfully completed and persisted!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="research/phase7_recovery/lungvision_phase7/manifests/nih_phase7_split_manifest.csv")
    parser.add_argument("--checkpoint", default="models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth")
    parser.add_argument("--output_dir", default="research/phase8_independent_audit")
    parser.add_argument("--image_root", default="/kaggle/input/datasets/nih-chest-xrays/data")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    run_phase8_official_test_audit(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        image_root=args.image_root,
        batch_size=args.batch_size
    )
