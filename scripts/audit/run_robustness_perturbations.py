"""
LungVision AI — Phase 8 Image Corruption & Distribution-Shift Testing Engine.

Evaluates the frozen Phase7MultiScaleDenseNet121 model under controlled perturbations:
1. Baseline (unperturbed)
2. Brightness +20%
3. Brightness -20%
4. Contrast +30%
5. Contrast -30%
6. Gaussian Blur (sigma=1)
7. Gaussian Blur (sigma=2)
8. Gaussian Noise (std=0.05)
9. JPEG Compression (quality=30)
10. Resolution Reduction (112x112 -> 224x224)
11. Rotation (+5 degrees)
12. Rotation (-5 degrees)
13. Mild Center Crop (90% crop)

Measures probability drift, flip rate, and degradation metrics.
"""

import io
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
import torch
import torch.nn as nn
from torchvision import transforms

from backend.app.models.multiscale_densenet import Phase7MultiScaleDenseNet121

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

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

OUTPUT_DIR = Path("research/phase8_independent_audit/robustness")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_frozen_model():
    ckpt_path = "models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth"
    model = Phase7MultiScaleDenseNet121()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def preprocess_image(img: Image.Image) -> torch.Tensor:
    img_rgb = img.convert("RGB")
    t = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    return t(img_rgb).unsqueeze(0)


def apply_perturbation(img: Image.Image, p_type: str) -> Image.Image:
    img_rgb = img.convert("RGB")
    if p_type == "baseline":
        return img_rgb
    elif p_type == "brightness_plus_20":
        return ImageEnhance.Brightness(img_rgb).enhance(1.20)
    elif p_type == "brightness_minus_20":
        return ImageEnhance.Brightness(img_rgb).enhance(0.80)
    elif p_type == "contrast_plus_30":
        return ImageEnhance.Contrast(img_rgb).enhance(1.30)
    elif p_type == "contrast_minus_30":
        return ImageEnhance.Contrast(img_rgb).enhance(0.70)
    elif p_type == "blur_sigma_1":
        return img_rgb.filter(ImageFilter.GaussianBlur(radius=1.0))
    elif p_type == "blur_sigma_2":
        return img_rgb.filter(ImageFilter.GaussianBlur(radius=2.0))
    elif p_type == "gaussian_noise":
        arr = np.array(img_rgb).astype(np.float32) / 255.0
        noise = np.random.RandomState(42).normal(0, 0.05, arr.shape)
        noisy = np.clip(arr + noise, 0, 1) * 255.0
        return Image.fromarray(noisy.astype(np.uint8))
    elif p_type == "jpeg_compression_q30":
        buf = io.BytesIO()
        img_rgb.save(buf, format="JPEG", quality=30)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    elif p_type == "resolution_downsample_112":
        down = img_rgb.resize((112, 112), Image.Resampling.BILINEAR)
        return down.resize((224, 224), Image.Resampling.BILINEAR)
    elif p_type == "rotation_plus_5":
        return img_rgb.rotate(5, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    elif p_type == "rotation_minus_5":
        return img_rgb.rotate(-5, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    elif p_type == "center_crop_90":
        w, h = img_rgb.size
        crop_w, crop_h = int(w * 0.90), int(h * 0.90)
        left = (w - crop_w) // 2
        top = (h - crop_h) // 2
        return img_rgb.crop((left, top, left + crop_w, top + crop_h)).resize((w, h), Image.Resampling.BILINEAR)
    else:
        raise ValueError(f"Unknown perturbation: {p_type}")


def main():
    print("Loading frozen MultiScaleDenseNet121 model...")
    model = load_frozen_model()

    # Discover candidate test images
    sample_paths = [
        "frontend/public/samples/sample_frontal.png",
        "frontend/public/samples/sample_lateral.png",
        "test/Cardiomegaly.jpg",
        "test/Edema.jpg",
        "test/pneumonia.png",
        "test/Atelectasis.jpg",
        "test/3d testing/front.jpg",
        "test/3d testing/side.jpg"
    ]
    valid_paths = [p for p in sample_paths if Path(p).exists()]
    print(f"Found {len(valid_paths)} radiographs for perturbation benchmarking.")

    perturbation_types = [
        "baseline",
        "brightness_plus_20",
        "brightness_minus_20",
        "contrast_plus_30",
        "contrast_minus_30",
        "blur_sigma_1",
        "blur_sigma_2",
        "gaussian_noise",
        "jpeg_compression_q30",
        "resolution_downsample_112",
        "rotation_plus_5",
        "rotation_minus_5",
        "center_crop_90"
    ]

    # Baseline inferences
    baseline_preds = {}
    with torch.no_grad():
        for p in valid_paths:
            img = Image.open(p)
            tensor = preprocess_image(img)
            logits = model(tensor)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            baseline_preds[p] = probs

    records = []
    stability_records = []

    with torch.no_grad():
        for p_type in perturbation_types:
            all_prob_diffs = []
            flips = 0
            total_evals = 0

            for p in valid_paths:
                orig_img = Image.open(p)
                pert_img = apply_perturbation(orig_img, p_type)
                tensor = preprocess_image(pert_img)
                logits = model(tensor)
                pert_probs = torch.sigmoid(logits).cpu().numpy().flatten()
                orig_probs = baseline_preds[p]

                for j, label in enumerate(LABELS):
                    o_prob = float(orig_probs[j])
                    p_prob = float(pert_probs[j])
                    diff = abs(p_prob - o_prob)
                    all_prob_diffs.append(diff)

                    th = LOCKED_THRESHOLDS[label]
                    o_bin = int(o_prob >= th)
                    p_bin = int(p_prob >= th)
                    if o_bin != p_bin:
                        flips += 1
                    total_evals += 1

                    stability_records.append({
                        "image_path": p,
                        "perturbation": p_type,
                        "disease": label,
                        "original_probability": round(o_prob, 6),
                        "perturbed_probability": round(p_prob, 6),
                        "absolute_diff": round(diff, 6),
                        "threshold": th,
                        "flipped_decision": bool(o_bin != p_bin)
                    })

            mean_diff = float(np.mean(all_prob_diffs))
            max_diff = float(np.max(all_prob_diffs))
            flip_rate = float(flips / total_evals) if total_evals > 0 else 0.0

            records.append({
                "perturbation": p_type,
                "n_radiographs": len(valid_paths),
                "total_evaluations": total_evals,
                "mean_abs_probability_drift": round(mean_diff, 6),
                "max_abs_probability_drift": round(max_diff, 6),
                "decision_flip_rate": round(flip_rate, 6),
                "decision_flips_count": flips,
                "stability_pass": bool(flip_rate < 0.15)
            })

    metrics_df = pd.DataFrame(records)
    metrics_csv = OUTPUT_DIR / "perturbation_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    print(f"Saved perturbation metrics to: {metrics_csv}")
    print(metrics_df.to_string())

    stability_df = pd.DataFrame(stability_records)
    stability_csv = OUTPUT_DIR / "prediction_stability.csv"
    stability_df.to_csv(stability_csv, index=False)
    print(f"Saved prediction stability detail to: {stability_csv}")


if __name__ == "__main__":
    main()
