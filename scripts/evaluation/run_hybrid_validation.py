"""
CLI runner for the 4-Arm Hybrid Clinical AI Validation Protocol.
Runs a dry-run verification against an adjudicated evaluation JSON file (or synthetic schema sanity check).
"""

import argparse
import json
from pathlib import Path
from backend.services.hybrid_evidence.validation_benchmark import evaluate_four_arm_hybrid_study


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-Arm Hybrid Clinical AI Research Benchmark")
    parser.add_argument("--input-json", type=str, required=True, help="Path to held-out adjudicated evaluation records JSON")
    parser.add_argument("--output-json", type=str, default=None, help="Optional output path for benchmark summary")
    args = parser.parse_args()

    payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    records = payload["records"] if isinstance(payload, dict) else payload
    dev_pids = payload.get("dev_patient_ids") if isinstance(payload, dict) else None

    summary = evaluate_four_arm_hybrid_study(records, dev_patient_ids=dev_pids)
    text = json.dumps(summary, indent=2)
    if args.output_json:
        Path(args.output_json).write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
