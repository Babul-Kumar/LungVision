import os
import sys
import time
import subprocess
from pathlib import Path

EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUTPUT_DIR = Path("reports/phase3/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHOTS = [
    ("01_dashboard.png", "http://localhost:5173/dashboard", 3000),
    ("02_xray_analysis.png", "http://localhost:5173/xray", 3000),
    ("03_dual_view_cxr.png", "http://localhost:5173/dual-view", 3500),
    ("04_ct_explorer_3d.png", "http://localhost:5173/ct-explorer", 4000),
    ("05_mpr_axial.png", "http://localhost:5173/ct-explorer?tab=mpr&view=axial", 3500),
    ("06_mpr_coronal.png", "http://localhost:5173/ct-explorer?tab=mpr&view=coronal", 3500),
    ("07_mpr_sagittal.png", "http://localhost:5173/ct-explorer?tab=mpr&view=sagittal", 3500),
    ("08_research_benchmarks.png", "http://localhost:5173/research", 3500),
    ("09_model_registry.png", "http://localhost:5173/models", 3000),
    ("10_session_history.png", "http://localhost:5173/history", 3000),
    ("11_settings.png", "http://localhost:5173/settings", 3000),
    ("12_documentation.png", "http://localhost:5173/docs", 3000),
]

def capture_screenshot(filename: str, url: str, budget_ms: int):
    dest_path = (OUTPUT_DIR / filename).resolve()
    print(f"Capturing [{filename}] from {url}...")
    args = [
        EDGE_EXE,
        "--headless",
        "--hide-scrollbars",
        f"--screenshot={str(dest_path)}",
        "--window-size=1440,900",
        f"--virtual-time-budget={budget_ms}",
        url,
    ]
    res = subprocess.run(args, capture_output=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"  -> Saved {filename} ({dest_path.stat().st_size // 1024} KB)")
        return True
    else:
        print(f"  -> FAILED to capture {filename}")
        return False

def main():
    if not Path(EDGE_EXE).exists():
        print(f"Error: Edge executable not found at {EDGE_EXE}")
        return 1

    success_count = 0
    for filename, url, budget in SHOTS:
        if capture_screenshot(filename, url, budget):
            success_count += 1
        time.sleep(0.5)

    print(f"\nCaptured {success_count}/{len(SHOTS)} screenshots into {OUTPUT_DIR}")
    return 0 if success_count == len(SHOTS) else 1

if __name__ == "__main__":
    sys.exit(main())
