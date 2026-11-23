"""
Task A — Live Production vs Reference Inference Comparison
Executes Path A (FastAPI TestClient), Path B (Production Engine), and Path C (Standalone Reference).
"""

import hashlib
import io
import json
import pathlib
import sys
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from fastapi.testclient import TestClient

# Ensure backend importable
sys.path.insert(0, str(pathlib.Path(".").resolve()))

from backend.app.main import create_application
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.inference.calibration import OperatingPoint, PHASE7_F1_OPTIMAL_THRESHOLDS
from backend.app.models.multiscale_densenet import Phase7MultiScaleDenseNet121, DISEASE_LABELS

IMAGE_PATH = pathlib.Path("test/Cardiomegaly.jpg")
CHECKPOINT_PATH = pathlib.Path("models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth")
EXPECTED_SHA = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"

def run_task_a():
    img_bytes = IMAGE_PATH.read_bytes()
    img_sha256 = hashlib.sha256(img_bytes).hexdigest()
    
    # -------------------------------------------------------------
    # PATH A: Live API
    # -------------------------------------------------------------
    app = create_application()
    client = TestClient(app)
    
    files = {"file": ("Cardiomegaly.jpg", img_bytes, "image/jpeg")}
    data = {
        "model_id": "lungvision_phase7_msd121_224_direct",
        "operating_point": "operating_point_A_f1_optimal"
    }
    
    resp = client.post("/api/v1/xray/predict", files=files, data=data)
    assert resp.status_code == 200, f"API error: {resp.status_code} {resp.text}"
    api_json = resp.json()
    
    # -------------------------------------------------------------
    # PATH B: Production Engine
    # -------------------------------------------------------------
    engine_res = prediction_engine.predict(img_bytes, operating_point=OperatingPoint.F1_OPTIMAL)
    
    # Also extract engine preprocessed tensor stats directly
    from backend.app.inference.preprocessing import phase7_preprocessor
    engine_tensor = phase7_preprocessor.preprocess(img_bytes)
    
    # -------------------------------------------------------------
    # PATH C: Standalone Reference Inference
    # -------------------------------------------------------------
    # 1. Independent preprocessing
    ref_pil = Image.open(io.BytesIO(img_bytes))
    ref_pil_dims = list(ref_pil.size) # [width, height]
    ref_rgb = ref_pil.convert("RGB")
    
    ref_transform = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    ref_tensor = ref_transform(ref_rgb).unsqueeze(0) # [1, 3, 224, 224]
    
    # 2. Independent Model & Weights Loading
    with open(CHECKPOINT_PATH, "rb") as f:
        ckpt_sha256 = hashlib.sha256(f.read()).hexdigest()
    assert ckpt_sha256 == EXPECTED_SHA, f"Checkpoint SHA mismatch: {ckpt_sha256}"
    
    ref_model = Phase7MultiScaleDenseNet121(num_classes=6)
    try:
        import torch.torch_version
        torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    ref_model.load_state_dict(state_dict, strict=True)
    ref_model.eval()
    
    # 3. Independent Forward Pass & Sigmoid
    with torch.inference_mode():
        ref_logits_tensor = ref_model(ref_tensor) # [1, 6]
        ref_probs_tensor = torch.sigmoid(ref_logits_tensor)
        
    ref_logits_arr = ref_logits_tensor.squeeze(0).numpy()
    ref_probs_arr = ref_probs_tensor.squeeze(0).numpy()
    
    ref_logits = {d: float(ref_logits_arr[i]) for i, d in enumerate(DISEASE_LABELS)}
    ref_probs = {d: float(ref_probs_arr[i]) for i, d in enumerate(DISEASE_LABELS)}
    ref_thresholds = {d: float(PHASE7_F1_OPTIMAL_THRESHOLDS[d]) for d in DISEASE_LABELS}
    ref_labels = {d: bool(ref_probs[d] >= ref_thresholds[d]) for d in DISEASE_LABELS}
    
    # Compute differences
    tensor_diff = (engine_tensor - ref_tensor).abs()
    max_tensor_diff = float(tensor_diff.max())
    
    comparison = {
        "input_image": {
            "path": str(IMAGE_PATH),
            "file_size_bytes": len(img_bytes),
            "sha256": img_sha256,
            "decoded_dimensions_wh": ref_pil_dims
        },
        "preprocessing_tensor": {
            "production_engine": {
                "shape": list(engine_tensor.shape),
                "min": float(engine_tensor.min()),
                "max": float(engine_tensor.max()),
                "mean": float(engine_tensor.mean()),
                "std": float(engine_tensor.std())
            },
            "reference": {
                "shape": list(ref_tensor.shape),
                "min": float(ref_tensor.min()),
                "max": float(ref_tensor.max()),
                "mean": float(ref_tensor.mean()),
                "std": float(ref_tensor.std())
            },
            "max_absolute_difference": max_tensor_diff
        },
        "path_a_live_api": {
            "model_id": api_json.get("model_id"),
            "operating_point_id": api_json.get("operating_point_id"),
            "raw_logits": api_json.get("raw_logits"),
            "raw_probabilities": api_json.get("raw_probabilities"),
            "thresholds": api_json.get("thresholds"),
            "predicted_labels": api_json.get("predicted_labels")
        },
        "path_b_production_engine": {
            "raw_logits": engine_res.get("raw_logits"),
            "probabilities": {d: v["probability"] for d, v in engine_res.get("findings", {}).items()},
            "thresholds": {d: v["threshold"] for d, v in engine_res.get("findings", {}).items()},
            "predicted_labels": {d: v["is_positive"] for d, v in engine_res.get("findings", {}).items()}
        },
        "path_c_standalone_reference": {
            "raw_logits": ref_logits,
            "probabilities": ref_probs,
            "thresholds": ref_thresholds,
            "predicted_labels": ref_labels
        },
        "numerical_differences": {}
    }
    
    # Logit and prob differences
    for d in DISEASE_LABELS:
        api_logit = api_json["raw_logits"][d]
        eng_logit = engine_res["raw_logits"][d]
        ref_l = ref_logits[d]
        
        api_prob = api_json["raw_probabilities"][d]
        eng_prob = engine_res["findings"][d]["probability"]
        ref_p = ref_probs[d]
        
        comparison["numerical_differences"][d] = {
            "api_vs_engine_logit_diff": abs(api_logit - eng_logit),
            "engine_vs_ref_logit_diff": abs(eng_logit - ref_l),
            "api_vs_ref_logit_diff": abs(api_logit - ref_l),
            "api_vs_engine_prob_diff": abs(api_prob - eng_prob),
            "engine_vs_ref_prob_diff": abs(eng_prob - ref_p),
            "api_vs_ref_prob_diff": abs(api_prob - ref_p),
            "all_labels_match": (
                api_json["predicted_labels"][d] == 
                engine_res["findings"][d]["is_positive"] == 
                ref_labels[d]
            )
        }
    
    out_file = pathlib.Path("PRODUCTION_REFERENCE_INFERENCE_COMPARISON.json")
    out_file.write_text(json.dumps(comparison, indent=2))
    print(f"Comparison saved to {out_file}")
    print("\nSummary Results:")
    print(f"Max Tensor Diff: {max_tensor_diff:.2e}")
    for d in DISEASE_LABELS:
        diffs = comparison["numerical_differences"][d]
        print(f"{d:15s}: Logit Diff={diffs['engine_vs_ref_logit_diff']:.2e}, "
              f"Prob Diff={diffs['engine_vs_ref_prob_diff']:.2e}, "
              f"Labels Match={diffs['all_labels_match']}")

if __name__ == "__main__":
    run_task_a()
