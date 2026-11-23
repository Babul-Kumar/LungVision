import pathlib
from backend.app.inference.prediction_engine import prediction_engine

test_dir = pathlib.Path("test")
for img_path in sorted(test_dir.glob("*.*")):
    if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".webp"]:
        continue
    img_bytes = img_path.read_bytes()
    print("=" * 60)
    print(f"File: {img_path.name} ({len(img_bytes)} bytes)")
    try:
        res = prediction_engine.predict(img_bytes)
        print("Status:", res.get("status"))
        for d, v in res.get("findings", {}).items():
            print(f"  {d:15s}: prob={v.get('probability'):.4f}, thresh={v.get('threshold'):.4f}, pos={v.get('is_positive')}")
        print("Raw logits:", {k: round(v, 4) for k, v in res.get("raw_logits", {}).items()})
    except Exception as e:
        print("Error:", e)
