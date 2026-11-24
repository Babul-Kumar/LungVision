import os
import shutil
import subprocess
import time

edge_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
dest_dir = os.path.abspath("reports/lungvision3/final_visual_verification/model_selection_removal")
artifacts_dir = r"C:\Users\babul\.gemini\antigravity\brain\3a53d896-75b5-4844-9385-f403f0e097be"
os.makedirs(dest_dir, exist_ok=True)
os.makedirs(artifacts_dir, exist_ok=True)

# 5 Required Verification Screenshots
targets = [
    (
        "xray_patient_mode.png",
        "http://localhost:5173/xray?view=patient&sample=true",
        "X-ray Analysis page in Patient Mode (clean, zero manual model selection cards, zero dropdowns)"
    ),
    (
        "xray_doctor_mode.png",
        "http://localhost:5173/xray?view=doctor&sample=true",
        "X-ray Analysis page in Doctor Mode (clean CTA, 5-model automated overview, no manual model cards)"
    ),
    (
        "xray_inference_loading.png",
        "http://localhost:5173/xray?view=doctor&sample=true&loading=true",
        "Inference in progress (showing automated multi-model orchestration status, 4-stage pipeline tracker, laser sweep)"
    ),
    (
        "xray_consensus_results.png",
        "http://localhost:5173/xray?view=doctor&sample=true&analyze=true",
        "Results view (14-disease panel with consensus synthesis, agreement scores, normal probability gauge)"
    ),
    (
        "xray_advanced_details.png",
        "http://localhost:5173/xray?view=doctor&sample=true&advanced=true",
        "Expanded Advanced Model & Inference Details accordion showing 5-model breakdown, checkpoints, SHA-256 digests, and calibration"
    ),
]

print("Starting headless browser capture of automated inference UX screenshots...")

success = 0
for idx, (filename, url, description) in enumerate(targets, 1):
    out_path = os.path.join(dest_dir, filename)
    cmd = [
        edge_path,
        "--headless",
        "--disable-gpu",
        "--virtual-time-budget=6000",
        f"--screenshot={out_path}",
        "--window-size=1440,900",
        url,
    ]
    try:
        subprocess.run(cmd, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
            size_kb = os.path.getsize(out_path) / 1024
            print(f"[{idx}/5] SUCCESS: {filename} ({size_kb:.1f} KB) - {description}")
            # Also copy to artifacts directory for direct chat linking
            shutil.copy2(out_path, os.path.join(artifacts_dir, filename))
            success += 1
        else:
            print(f"[{idx}/5] FAILED: {filename}")
    except Exception as e:
        print(f"[{idx}/5] ERROR capturing {filename}: {e}")

print(f"\nVerification screenshot capture finished: {success}/{len(targets)} captured successfully.")
