import sys
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.inference.prediction_engine import prediction_engine
from backend.app.inference.calibration import OperatingPoint, calibration_manager

image_path = PROJECT_ROOT / 'frontend' / 'public' / 'samples' / 'sample_frontal.png'
if not image_path.exists():
    image_path = PROJECT_ROOT / 'frontend' / 'dist' / 'samples' / 'sample_frontal.png'

print('Calibration Manager Default Active Point:', calibration_manager.active_point)
print('Thresholds under Active Point:', calibration_manager.get_thresholds())

with open(image_path, 'rb') as f:
    img_bytes = f.read()

res = prediction_engine.predict(img_bytes)
print('\nProduction Prediction Status:', res.get('status', 'OK'))
print('Findings Map:')
for disease, finding in res['findings'].items():
    print(f"  {disease:<15}: prob={finding['probability']:.4f}, thresh={finding['threshold']:.4f}, is_positive={finding['is_positive']}, conf={finding['confidence_level']}")
print('\nUncertainty Summary:', res['uncertainty'])
