import time
import torch
import numpy as np
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.services.xray_service import xray_service

print("=== FORENSIC TIMING AND EXECUTION TEST ===")
print("Device:", prediction_engine.device)
print("Model class:", type(prediction_engine.model).__name__)
print("Model training state:", prediction_engine.model.training)
print("Checkpoint SHA256:", prediction_engine.checkpoint_sha256)

with open("research/clinical_trials_and_evidence/external_validation_readiness/vindr_dicom_preview.png", "rb") as f:
    img_bytes = f.read()

# Warmup run
t0 = time.perf_counter()
res0 = prediction_engine.predict(img_bytes)
t_cold = (time.perf_counter() - t0) * 1000

# Benchmark 20 warm runs for prediction_engine
times = []
for i in range(20):
    t_start = time.perf_counter()
    res = prediction_engine.predict(img_bytes)
    t_end = time.perf_counter()
    times.append((t_end - t_start) * 1000)

print(f"Prediction Engine Cold run latency: {t_cold:.2f} ms")
print(f"Prediction Engine Warm median latency: {np.median(times):.2f} ms")
print(f"Prediction Engine Warm min latency: {np.min(times):.2f} ms")
print(f"Prediction Engine Warm max latency: {np.max(times):.2f} ms")

# Also test xray_service.predict_multilabel
xray_times = []
for i in range(20):
    t_start = time.perf_counter()
    res_xray = xray_service.predict_multilabel(img_bytes, model_id="lungvision_phase7_msd121_224_direct")
    t_end = time.perf_counter()
    xray_times.append((t_end - t_start) * 1000)

print(f"XRayService.predict_multilabel Warm median latency: {np.median(xray_times):.2f} ms")

print("\nSample prediction findings:")
for k, v in res["findings"].items():
    print(f"  {k}: prob={v['probability']:.4f}, flag={v['is_positive']}")
