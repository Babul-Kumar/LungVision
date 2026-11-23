"""
Phase 10A Benchmark & Edge Case Reliability Measurement Script.
"""

import io
import time
import psutil
import os
import sys
from pathlib import Path
import json

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.models.multiscale_densenet import Phase7MultiScaleDenseNet121, DISEASE_LABELS


def run_benchmark():
    print("=" * 70)
    print("LUNGVISION AI: PHASE 10A PERFORMANCE & RELIABILITY BENCHMARK")
    print("=" * 70)

    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / (1024 * 1024)
    print(f"Initial Memory Footprint: {mem_before:.2f} MB")

    # 1. Measure model initialization time
    t0 = time.perf_counter()
    model = Phase7MultiScaleDenseNet121(pretrained=False, dropout=0.25)
    ckpt_path = "models/multiscale_densenet121/phase10A_best.pth"
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    init_time_ms = (time.perf_counter() - t0) * 1000.0

    mem_after = process.memory_info().rss / (1024 * 1024)
    model_mem_mb = mem_after - mem_before
    print(f"Model State-Dict Load Time: {init_time_ms:.2f} ms")
    print(f"Memory Increment for Model: {model_mem_mb:.2f} MB (Total: {mem_after:.2f} MB)")

    # 2. Sequential Inference Latency (10 runs)
    print("\n--- Measuring 10 Sequential Inferences ---")
    latencies = []
    engine_telemetry = []

    # Create realistic test image
    np.random.seed(42)
    x = np.linspace(30, 220, 256, dtype=np.uint8)
    arr = np.tile(x, (256, 1))
    noise = np.random.randint(-15, 15, (256, 256), dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    # Warmup
    _ = prediction_engine.predict(img_bytes, model_id="lungvision_phase10a_msd121_224_direct", generate_cam=False)

    for i in range(10):
        t_start = time.perf_counter()
        res = prediction_engine.predict(img_bytes, model_id="lungvision_phase10a_msd121_224_direct", generate_cam=False)
        duration = (time.perf_counter() - t_start) * 1000.0
        latencies.append(duration)
        engine_telemetry.append(res["telemetry"])
        print(f"Run {i+1:02d}: Total {duration:.2f} ms | Forward Pass: {res['telemetry']['forward_pass_ms']:.2f} ms")

    latencies = np.array(latencies)
    fwd_times = np.array([t["forward_pass_ms"] for t in engine_telemetry])
    prep_times = np.array([t["preprocessing_ms"] for t in engine_telemetry])
    cal_times = np.array([t["calibration_ms"] for t in engine_telemetry])

    print("\nLatency Summary (10 Sequential Runs on CPU):")
    print(f"  Mean Total Latency:    {np.mean(latencies):.2f} ms (+/- {np.std(latencies):.2f} ms)")
    print(f"  Median Latency:        {np.median(latencies):.2f} ms")
    print(f"  Min / Max Latency:     {np.min(latencies):.2f} ms / {np.max(latencies):.2f} ms")
    print(f"  Mean Preprocessing:    {np.mean(prep_times):.2f} ms")
    print(f"  Mean Forward Pass:     {np.mean(fwd_times):.2f} ms")
    print(f"  Mean Threshold/Uncert: {np.mean(cal_times):.2f} ms")

    # Grad-CAM Latency
    t_cam = time.perf_counter()
    cam_res = prediction_engine.predict(img_bytes, model_id="lungvision_phase10a_msd121_224_direct", generate_cam=True)
    cam_duration = (time.perf_counter() - t_cam) * 1000.0
    print(f"  Grad-CAM Combined Run: {cam_duration:.2f} ms (CAM Generation: {cam_res['telemetry']['gradcam_ms']:.2f} ms)")

    # 3. Edge Case & Error Handling via FastAPI TestClient
    print("\n--- Testing Edge Cases & Failure Modes via HTTP API ---")
    client = TestClient(app)

    # Edge Case 1: Empty file (0 bytes)
    r_empty = client.post("/api/v1/xray/predict", files={"file": ("empty.png", b"", "image/png")})
    print(f"Edge Case 1 (Empty file): HTTP {r_empty.status_code} | Detail: {r_empty.json().get('error', {}).get('message', r_empty.text)[:80]}")
    assert r_empty.status_code == 400

    # Edge Case 2: Corrupt bitstream
    r_corrupt = client.post("/api/v1/xray/predict", files={"file": ("corrupt.png", b"NOT_A_PNG_HEADER", "image/png")})
    print(f"Edge Case 2 (Corrupt file): HTTP {r_corrupt.status_code} | Detail: {r_corrupt.json().get('error', {}).get('message', r_corrupt.text)[:80]}")
    assert r_corrupt.status_code == 400

    # Edge Case 3: Completely uniform blank image
    blank_img = Image.new("L", (256, 256), color=128)
    b_buf = io.BytesIO()
    blank_img.save(b_buf, format="PNG")
    r_blank = client.post("/api/v1/xray/predict", files={"file": ("blank.png", b_buf.getvalue(), "image/png")})
    print(f"Edge Case 3 (Blank uniform): HTTP {r_blank.status_code} | Detail: {r_blank.json().get('error', {}).get('message', r_blank.text)[:80]}")
    assert r_blank.status_code == 400

    # Edge Case 4: Sub-minimum resolution (<128x128)
    tiny_img = Image.new("L", (64, 64), color=100)
    t_buf = io.BytesIO()
    tiny_img.save(t_buf, format="PNG")
    r_tiny = client.post("/api/v1/xray/predict", files={"file": ("tiny.png", t_buf.getvalue(), "image/png")})
    print(f"Edge Case 4 (Tiny 64x64): HTTP {r_tiny.status_code} | Detail: {r_tiny.json().get('error', {}).get('message', r_tiny.text)[:80]}")
    assert r_tiny.status_code == 400

    # Edge Case 5: Valid authentic radiograph (Vindr preview)
    vindr_path = "research/clinical_trials_and_evidence/external_validation_readiness/vindr_dicom_preview.png"
    if os.path.exists(vindr_path):
        with open(vindr_path, "rb") as f:
            v_bytes = f.read()
        r_valid = client.post("/api/v1/xray/predict", files={"file": ("vindr.png", v_bytes, "image/png")})
        print(f"Edge Case 5 (Authentic CXR): HTTP {r_valid.status_code} | Flagged: {r_valid.json().get('summary', {}).get('flagged_conditions_count')} | Model: {r_valid.json().get('model', {}).get('id')}")
        assert r_valid.status_code == 200

    # 4. Cardiomegaly Test Case Parity & Comparison (Phase 10A vs Phase 7)
    cardio_path = "test/Cardiomegaly.jpg"
    if os.path.exists(cardio_path):
        print("\n--- Cardiomegaly Sample Image Direct Comparison (test/Cardiomegaly.jpg) ---")
        with open(cardio_path, "rb") as f:
            c_bytes = f.read()

        p10_res = prediction_engine.predict(c_bytes, model_id="lungvision_phase10a_msd121_224_direct")
        p7_res = prediction_engine.predict(c_bytes, model_id="lungvision_phase7_msd121_224_direct")

        print(f"{'Condition':<16} | {'Phase 10A Prob':<14} | {'Phase 7 Prob':<14} | {'Phase 10A Thresh':<16} | {'P10A Flag':<10}")
        print("-" * 75)
        for d in DISEASE_LABELS:
            p10_p = p10_res['findings'][d]['probability']
            p7_p = p7_res['findings'][d]['probability']
            p10_th = p10_res['findings'][d]['threshold']
            p10_fl = p10_res['findings'][d]['is_positive']
            print(f"{d:<16} | {p10_p*100:6.2f}%        | {p7_p*100:6.2f}%        | {p10_th*100:6.2f}%          | {str(p10_fl):<10}")

    print("\nBENCHMARK COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    run_benchmark()
