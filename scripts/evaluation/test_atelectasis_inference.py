import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import numpy as np
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.inference.calibration import (
    PHASE7_F1_OPTIMAL_THRESHOLDS,
    PHASE7_BALANCED_YOUDEN_THRESHOLDS,
)
from backend.app.services.xray_service import DEFAULT_NIH_THRESHOLDS

sample_files = set(os.listdir('sample data'))
manifest = pd.read_csv('data/manifests/nih_manifest.csv')
sample_manifest = manifest[manifest['Image Index'].isin(sample_files)]

pure_atel = sample_manifest[sample_manifest['Finding Labels'] == 'Atelectasis']['Image Index'].tolist()
print('Pure Atelectasis images in sample data/:', pure_atel)

for fname in pure_atel:
    fpath = f'sample data/{fname}'
    res = prediction_engine.predict(fpath)
    if 'findings' not in res:
        print(f"Skipping {fname}: {res.get('error', 'Unknown rejection')}")
        continue
    findings = res['findings']
    
    print(f'\n--- Image: {fname} ---')
    print(f'{"Disease":15s} | {"Prob":8s} | {"F1_Th":8s} | {"Flag_F1":8s} | {"Youden_Th":10s} | {"Flag_Yd":8s} | {"NIH_Th":8s} | {"Flag_NIH":8s}')
    for d in ['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax']:
        prob = findings[d]['probability']
        th_f1 = PHASE7_F1_OPTIMAL_THRESHOLDS[d]
        flag_f1 = prob >= th_f1
        th_yd = PHASE7_BALANCED_YOUDEN_THRESHOLDS[d]
        flag_yd = prob >= th_yd
        th_nih = DEFAULT_NIH_THRESHOLDS[d]
        flag_nih = prob >= th_nih
        print(f'{d:15s} | {prob:.4f}   | {th_f1:.4f}   | {str(flag_f1):8s} | {th_yd:.4f}     | {str(flag_yd):8s} | {th_nih:.4f}   | {str(flag_nih):8s}')
