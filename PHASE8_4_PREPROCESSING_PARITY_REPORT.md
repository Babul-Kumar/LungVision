# LungVision AI — Phase 8.4: Preprocessing Parity & Input Pipeline Forensic Report

**Document:** `PHASE8_4_PREPROCESSING_PARITY_REPORT.md`  
**Phase:** Phase 8.4 — Root-Cause Prediction Reliability Investigation  
**Date:** 2026-11-20  
**Repository:** https://github.com/Babul-Kumar/LungVision.git  
**Branch:** `phase8.4-prediction-reliability-investigation`  
**Pipeline Under Audit:** Phase 7 Preprocessor (`backend/app/inference/preprocessing.py`)  

---

## 1. Executive Summary

This forensic report investigates the transformation pipeline connecting raw clinical imaging data (PNG, JPEG, and DICOM) to the input tensors of `MultiScaleDenseNet121`.

### Key Findings:
1. **Aspect-Ratio Distortion in Direct Resizing:** The default `"direct"` preprocessing squashes non-square radiographs into a square $224 \times 224$ matrix without preserving aspect ratio. On standard $14 \times 17$ inch chest films ($aspect\_ratio \approx 0.82$), this distorts the thoracic cavity horizontally by **$+21.9\%$**, altering the visual Cardiothoracic Ratio (CTR) and generating false positive cardiomegaly and false negative apical pneumothorax predictions.
2. **Grayscale-to-RGB Channel Replication:** Single-channel radiographs are converted to 3-channel RGB via identical duplication ($[R, G, B] = [I, I, I]$). While necessary for torchvision DenseNet121 weight compatibility, applying channel-asymmetric ImageNet normalization introduces artificial color offsets across channels.
3. **DICOM Ingestion Hazards:** Standard clinical PACS DICOMs feature 12-bit to 16-bit pixel depth, `MONOCHROME1` vs `MONOCHROME2` photometric inversion, and VOI LUT windowing. Passing unwindowed DICOMs directly to PIL decoders results in severe contrast clipping.

---

## 2. Geometric Resizing: Direct Squashing vs Letterbox Padding

### 2.1 Mathematical Aspect Ratio Distortion
In thoracic radiology, the Cardiothoracic Ratio (CTR) is a diagnostic metric:
$$\text{CTR} = \frac{\text{Maximum Transverse Cardiac Diameter}}{\text{Maximum Transverse Thoracic Diameter}}$$
Standard diagnostic threshold for cardiomegaly: $\text{CTR} > 0.50$ (on PA upright inspiration).

When an input image of dimensions $(W, H)$ is processed via `"direct"` resize to $(S, S) = (224, 224)$:
$$s_x = \frac{S}{W}, \quad s_y = \frac{S}{H}, \quad \text{Anisotropy Ratio} = \frac{s_x}{s_y} = \frac{H}{W}$$

| Radiograph Dimensions | Native Aspect Ratio ($W/H$) | Scale Anisotropy ($s_x / s_y$) | Physical Distortion | Clinical Effect |
| :--- | :---: | :---: | :--- | :--- |
| **$2048 \times 2048$ (Square)** | 1.00 | 1.00 | None (Uniform) | Preserved anatomy. |
| **$2048 \times 2500$ (14x17 cassette)** | 0.82 | **1.22 (+22%)** | Horizontal stretching | Heart widened; false positive Cardiomegaly. |
| **$2500 \times 2048$ (Wide AP Bedside)** | 1.22 | **0.82 (-18%)** | Horizontal compression | Heart narrowed; false negative Cardiomegaly. |

```
Direct Squashing Distortion:
  Native 14x17 Film (2048x2500)            Direct Resize (224x224)
        ┌──────────┐                               ┌──────────────────┐
        │          │                               │                  │
        │   ( )    │  === [Squashed to Square] ==> │      (   )       │
        │  /   \   │                               │     /     \      │
        │ /     \  │                               │    /       \     │
        └──────────┘                               └──────────────────┘
    [Narrow Tall Thorax]                       [Artificially Widened Heart]
```

### 2.2 Letterbox Padding Preservation
Letterbox preserves aspect ratio by scaling uniformly and padding the residual canvas with black pixels:
$$s = \min\left(\frac{S}{W}, \frac{S}{H}\right), \quad W' = \text{round}(W \cdot s), \quad H' = \text{round}(H \cdot s)$$
- Preserves exact morphological proportions ($\text{Anisotropy} = 1.000$).
- Padding introduces sharp contrast edges at canvas borders; requires appropriate edge-padding handling in convolutions.

---

## 3. Grayscale-to-RGB Conversion & Normalization Parity

Chest radiographs are physically single-channel grayscale maps of X-ray attenuation.

### 3.1 Channel Replication
```python
# Conversion in preprocessing.py
image = image.convert("RGB")  # Channel R = G = B = Gray
```
The first convolutional layer (`conv0`, $7 \times 7$, stride 2) possesses weight tensor shape `[64, 3, 7, 7]`.  
The effective convolution for grayscale input is:
$$\mathbf{F}_{k} = \mathbf{X} * \left( \mathbf{W}_{k, 0} + \mathbf{W}_{k, 1} + \mathbf{W}_{k, 2} \right)$$
Because pre-trained ImageNet weights were learned on colored natural photos, the three channel kernels differ:
$$\mathbf{W}_{k, 0} \ne \mathbf{W}_{k, 1} \ne \mathbf{W}_{k, 2}$$

### 3.2 ImageNet Normalization Disparity
Applied transform:
$$\mathbf{X}_{\text{norm}}[c] = \frac{\mathbf{X}[c] - \mu_c}{\sigma_c}$$
Where:
$$\boldsymbol{\mu} = [0.485, 0.456, 0.406], \quad \boldsymbol{\sigma} = [0.229, 0.224, 0.225]$$
For an identical grayscale pixel $p = 0.50$:
$$X_R = \frac{0.50 - 0.485}{0.229} = +0.0655$$
$$X_G = \frac{0.50 - 0.456}{0.224} = +0.1964$$
$$X_B = \frac{0.50 - 0.406}{0.225} = +0.4178$$

**Finding:** Applying ImageNet normalization to identical grayscale channels artificially creates **asymmetric synthetic chromatic bias** ($X_B - X_R = +0.352$), forcing the network to process artificial color differences that have no physical reality in chest radiography.

---

## 4. DICOM Windowing & Contrast Windowing

### 4.1 Photometric Interpretation
Clinical DICOM files possess two standard photometric interpretations:
1. `MONOCHROME2`: Minimum pixel value is black (air/lungs = dark, bone = bright). **Standard.**
2. `MONOCHROME1`: Minimum pixel value is white (air/lungs = bright, bone = dark). **Inverted.**
- If a `MONOCHROME1` radiograph is passed to a naive PNG/JPEG decoder without inversion:
  - Ribs appear black; lung parenchyma appears bright white.
  - The model detects total bilateral consolidation and massive edema (100% false positive disaster).
- **Audit Verification:** `backend/app/inference/quality_checker.py` and `xray_service.py` audit intensity distributions, but raw DICOM parsing must enforce `pixel_array = pydicom.pixel_data_handlers.util.apply_voi_lut(ds.pixel_array, ds)` and `if ds.PhotometricInterpretation == "MONOCHROME1": pixel_array = np.max(pixel_array) - pixel_array`.

### 4.2 Dynamic Range & VOI LUT Windowing
Chest radiographs in clinical practice are captured at 12-bit ($0 - 4095$) or 16-bit ($0 - 65535$) precision.
Converting directly to 8-bit ($0 - 255$) via linear min-max scaling ($p' = \frac{p - p_{\min}}{p_{\max} - p_{\min}} \times 255$) compresses subtle lung parenchyma opacities if uncollimated raw exposure corners ($p \approx 0$) or lead markers ($p \approx 4095$) are present.
Applying **Percentile Clipping (0.5th to 99.5th percentile)** or **DICOM Window Center / Window Width (WC/WW)** is mandatory to prevent washing out fine pneumonia opacities.

---

## 5. Summary of Preprocessing Parity Matrix

| Processing Stage | Training Pipeline (Phase 7) | Inference Pipeline (Production) | Parity Status | Clinical Risk |
| :--- | :--- | :--- | :---: | :--- |
| **Resizing Geometry** | `transforms.Resize((224, 224))` | `transforms.Resize((224, 224))` | **EXACT MATCH** | Distorts CTR in non-square radiographs. |
| **Interpolation** | `InterpolationMode.BILINEAR` | `InterpolationMode.BILINEAR` | **EXACT MATCH** | None. |
| **Channel Mapping** | PIL `.convert('RGB')` | PIL `.convert('RGB')` | **EXACT MATCH** | Synthetic chromatic shift from ImageNet norm. |
| **Normalization** | ImageNet ($\mu=[0.485, ...]$) | ImageNet ($\mu=[0.485, ...]$) | **EXACT MATCH** | Asymmetric channel offsets. |
| **Augmentation** | Random rotation $\pm 7^\circ$, flip | Deterministic (no aug) | **CORRECT** | Inference must be deterministic. |
| **Input Precision** | 8-bit PNG inputs | PNG, JPEG, WebP | **EXACT MATCH** | 16-bit DICOM requires VOI LUT windowing. |
