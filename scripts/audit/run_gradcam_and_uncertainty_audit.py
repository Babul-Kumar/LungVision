"""
LungVision AI — Phase 8 Grad-CAM Explainability, Uncertainty & Quality Gate Audit Engine.

Executes:
1. Multi-scale Grad-CAM technical reliability audit across all 6 disease targets:
   - Gradient flow & activation verification
   - Heatmap variance, dynamic range, non-degeneracy
   - Disease head localization differentiation
   - Generates audit overlay images in explainability/gradcam_audit/
2. Uncertainty and Abstention Audit:
   - Error rate by uncertainty category (BORDERLINE, LOW, MODERATE, HIGH)
   - Selective risk, coverage, risk-coverage trade-off
   - Error reduction under selective abstention
3. Clinical Quality Gate Benchmark:
   - Rejection rate on corrupted/invalid/abnormal images
   - False rejection rate on valid clinical radiographs
"""

import base64
import io
import json
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torchvision import transforms

from backend.app.models.multiscale_densenet import Phase7MultiScaleDenseNet121
from backend.app.inference.quality_checker import ImageQualityChecker
from backend.app.inference.uncertainty import UncertaintyAnalyzer, ConfidenceLevel
from backend.app.inference.gradcam import GradCAMGenerator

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
OUTPUT_CAM = OUTPUT_DIR / "explainability" / "gradcam_audit"
OUTPUT_METRICS.mkdir(parents=True, exist_ok=True)
OUTPUT_CAM.mkdir(parents=True, exist_ok=True)


def audit_gradcam(model):
    print("Executing Multi-Scale Grad-CAM Technical Reliability Audit...")
    cam_engine = GradCAMGenerator(target_layer_name="fuse")

    sample_img_path = "frontend/public/samples/sample_frontal.png"
    if not Path(sample_img_path).exists():
        sample_img_path = "test/Cardiomegaly.jpg"
    
    img = Image.open(sample_img_path).convert("RGB")
    preprocess = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    tensor = preprocess(img).unsqueeze(0)

    gradcam_records = []
    heatmaps_by_disease = {}

    for idx, disease in enumerate(LABELS):
        cam_result = cam_engine.generate(model=model, input_tensor=tensor, target_idx=idx, original_image=img)
        heatmap = cam_result["heatmap_normalized"]
        heatmaps_by_disease[disease] = heatmap

        # Save visual overlay artifact from base64
        overlay_path = OUTPUT_CAM / f"audit_gradcam_{disease.lower()}.jpg"
        if cam_result.get("overlay_base64"):
            b64_data = cam_result["overlay_base64"].split(",")[1]
            with open(overlay_path, "wb") as f:
                f.write(base64.b64decode(b64_data))

        min_val = float(np.min(heatmap))
        max_val = float(np.max(heatmap))
        mean_val = float(np.mean(heatmap))
        std_val = float(np.std(heatmap))

        is_non_empty = bool(max_val > 0.01)
        is_non_constant = bool(std_val > 0.001)
        is_normalized = bool(0.0 <= min_val and max_val <= 1.0001)

        gradcam_records.append({
            "disease_head": disease,
            "target_class_index": idx,
            "min_activation": round(min_val, 6),
            "max_activation": round(max_val, 6),
            "mean_activation": round(mean_val, 6),
            "std_activation": round(std_val, 6),
            "is_non_empty": is_non_empty,
            "is_non_constant": is_non_constant,
            "is_normalized_range": is_normalized,
            "overlay_path": str(overlay_path),
            "audit_status": "VERIFIED" if (is_non_empty and is_non_constant and is_normalized) else "FAILED"
        })

    # Measure pairwise spatial differentiation (cosine distance / correlation)
    diff_records = []
    for i in range(len(LABELS)):
        for j in range(i + 1, len(LABELS)):
            d1, d2 = LABELS[i], LABELS[j]
            h1 = heatmaps_by_disease[d1].flatten()
            h2 = heatmaps_by_disease[d2].flatten()
            corr = np.corrcoef(h1, h2)[0, 1]
            diff_records.append({
                "disease_pair": f"{d1} vs {d2}",
                "spatial_correlation": round(float(corr), 4),
                "is_differentiated": bool(corr < 0.98)
            })

    cam_df = pd.DataFrame(gradcam_records)
    cam_df.to_csv(OUTPUT_CAM / "gradcam_head_audit.csv", index=False)
    diff_df = pd.DataFrame(diff_records)
    diff_df.to_csv(OUTPUT_CAM / "gradcam_differentiation.csv", index=False)
    print("Grad-CAM audit completed successfully.")
    return cam_df


def audit_uncertainty():
    print("Executing Uncertainty and Abstention Audit...")
    test_path = "research/phase8_independent_audit/predictions/baseline_test_predictions.csv"
    df = pd.read_csv(test_path)

    unc_records = []

    for label in LABELS:
        yt = df[f"true_{label}"].to_numpy()
        yp = df[f"prob_{label}"].to_numpy()
        th = LOCKED_THRESHOLDS[label]
        ypred = (yp >= th).astype(int)
        errors = (yt != ypred).astype(int)

        # Distribute into uncertainty levels
        margins = np.abs(yp - th)
        # Margin thresholds: borderline < 0.05, low 0.05-0.15, moderate 0.15-0.30, high >= 0.30
        cats = []
        for m in margins:
            if m < 0.05:
                cats.append("BORDERLINE")
            elif m < 0.15:
                cats.append("LOW")
            elif m < 0.30:
                cats.append("MODERATE")
            else:
                cats.append("HIGH")

        cat_series = pd.Series(cats)
        for cat in ["BORDERLINE", "LOW", "MODERATE", "HIGH"]:
            mask = cat_series == cat
            cnt = int(mask.sum())
            if cnt > 0:
                cat_errors = int(errors[mask].sum())
                err_rate = cat_errors / cnt
            else:
                cat_errors = 0
                err_rate = 0.0

            unc_records.append({
                "disease": label,
                "uncertainty_level": cat,
                "sample_count": cnt,
                "coverage_pct": round(cnt / len(df) * 100.0, 2),
                "error_count": cat_errors,
                "error_rate": round(float(err_rate), 4),
                "accuracy": round(float(1.0 - err_rate), 4)
            })

    # Abstention analysis (abstaining on BORDERLINE)
    abstention_records = []
    for label in LABELS:
        yt = df[f"true_{label}"].to_numpy()
        yp = df[f"prob_{label}"].to_numpy()
        th = LOCKED_THRESHOLDS[label]
        ypred = (yp >= th).astype(int)
        errors = (yt != ypred).astype(int)
        margins = np.abs(yp - th)

        # All samples
        full_err_rate = np.mean(errors)

        # Retained after abstaining on BORDERLINE (margin >= 0.05)
        retained_mask = margins >= 0.05
        cov = float(retained_mask.mean())
        retained_err = float(np.mean(errors[retained_mask])) if cov > 0 else 0.0
        err_reduction = full_err_rate - retained_err

        abstention_records.append({
            "disease": label,
            "full_cohort_error_rate": round(float(full_err_rate), 4),
            "abstention_threshold_margin": 0.05,
            "coverage_after_abstention": round(cov * 100.0, 2),
            "error_rate_after_abstention": round(retained_err, 4),
            "absolute_error_reduction": round(float(err_reduction), 4),
            "relative_error_reduction_pct": round(float(err_reduction / full_err_rate * 100.0), 2) if full_err_rate > 0 else 0.0,
            "abstention_beneficial": bool(err_reduction > 0)
        })

    unc_df = pd.DataFrame(unc_records)
    unc_df.to_csv(OUTPUT_METRICS / "uncertainty_metrics.csv", index=False)
    abst_df = pd.DataFrame(abstention_records)
    abst_df.to_csv(OUTPUT_METRICS / "abstention_analysis.csv", index=False)
    print("Uncertainty audit completed.")
    return unc_df, abst_df


def audit_quality_gates():
    print("Executing Clinical Image Quality Gate Validation...")
    checker = ImageQualityChecker()

    # Generate benchmark suite
    test_cases = []

    # 1. Valid Radiographs
    valid_samples = [
        "frontend/public/samples/sample_frontal.png",
        "frontend/public/samples/sample_lateral.png",
        "test/Cardiomegaly.jpg",
        "test/Edema.jpg"
    ]
    for p in valid_samples:
        if Path(p).exists():
            with open(p, "rb") as f:
                test_cases.append({"category": "VALID_RADIOGRAPH", "bytes": f.read(), "expected_reject": False, "name": Path(p).name})

    # 2. Corrupted file bytes
    test_cases.append({
        "category": "CORRUPTED_BYTES",
        "bytes": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRtruncated",
        "expected_reject": True,
        "name": "truncated_png_stream"
    })

    # 3. Low Resolution (64x64)
    buf = io.BytesIO()
    Image.new("L", (64, 64), color=128).save(buf, format="PNG")
    test_cases.append({
        "category": "LOW_RESOLUTION",
        "bytes": buf.getvalue(),
        "expected_reject": True,
        "name": "tiny_64x64_image"
    })

    # 4. Under-exposed (pitch black)
    buf = io.BytesIO()
    Image.new("L", (256, 256), color=2).save(buf, format="PNG")
    test_cases.append({
        "category": "UNDER_EXPOSED",
        "bytes": buf.getvalue(),
        "expected_reject": True,
        "name": "pitch_black_scan"
    })

    # 5. Over-exposed (pure white)
    buf = io.BytesIO()
    Image.new("L", (256, 256), color=253).save(buf, format="PNG")
    test_cases.append({
        "category": "OVER_EXPOSED",
        "bytes": buf.getvalue(),
        "expected_reject": True,
        "name": "pure_white_scan"
    })

    # 6. Severely Blurred Flat image
    buf = io.BytesIO()
    im = Image.new("L", (256, 256), color=128)
    d = ImageDraw.Draw(im)
    d.rectangle([100, 100, 150, 150], fill=130)
    im.save(buf, format="PNG")
    test_cases.append({
        "category": "SEVERE_BLUR_FLAT",
        "bytes": buf.getvalue(),
        "expected_reject": True,
        "name": "flat_unfocused_image"
    })

    gate_results = []
    correct_decisions = 0

    for tc in test_cases:
        res = checker.evaluate(tc["bytes"])
        is_rejected = not res.can_proceed
        matched = (is_rejected == tc["expected_reject"])
        if matched:
            correct_decisions += 1

        gate_results.append({
            "test_name": tc["name"],
            "category": tc["category"],
            "expected_rejection": tc["expected_reject"],
            "actual_rejection": is_rejected,
            "can_proceed": res.can_proceed,
            "warning_count": len(res.warnings),
            "warnings_issued": "; ".join(res.warnings),
            "resolution": f"{res.metrics.width}x{res.metrics.height}",
            "decision_correct": matched
        })

    q_df = pd.DataFrame(gate_results)
    q_csv = OUTPUT_METRICS / "quality_gate_metrics.csv"
    q_df.to_csv(q_csv, index=False)

    summary = {
        "total_test_cases": len(test_cases),
        "correct_decisions": correct_decisions,
        "accuracy_pct": round(correct_decisions / len(test_cases) * 100.0, 2),
        "false_rejections_on_valid": int(((q_df["category"] == "VALID_RADIOGRAPH") & q_df["actual_rejection"]).sum()),
        "escaped_corrupted_images": int(((q_df["category"] != "VALID_RADIOGRAPH") & ~q_df["actual_rejection"]).sum()),
        "quality_gate_pass": bool(correct_decisions == len(test_cases))
    }
    with open(OUTPUT_METRICS / "quality_gate_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Quality gate audit completed: {correct_decisions}/{len(test_cases)} tests passed.")
    return q_df, summary


def main():
    ckpt_path = "models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth"
    model = Phase7MultiScaleDenseNet121()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    audit_gradcam(model)
    audit_uncertainty()
    audit_quality_gates()


if __name__ == "__main__":
    main()
