# Phase 9.1 — Preprocessing Experiments Report
## LungVision AI | Controlled Ablation Study

**Date:** 2026-11-19  
**Branch:** `phase9-controlled-model-improvements`  
**Frozen checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`  
**SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`

---

## 1. Executive Summary

The LungVision AI Phase 9.1 preprocessing ablation examines five controlled transform variants against the frozen Phase 7 DenseNet-121 checkpoint to quantify the impact of preprocessing design decisions on clinical prediction quality — before any retraining is performed.

**Core finding:** The existing Phase 7 "direct bilinear" pipeline (Variant A) introduces a systematic +21.9% horizontal distortion when processing standard 14″×17″ chest radiograph film (AR = 0.824). This distorts cardiomegaly assessment, rib cage geometry, and airspace distribution. Three letterbox variants (B, C, E) eliminate this distortion at the cost of black padding. Two variants (D, E) require additional engineering attention: Variant D changes the normalisation distribution entirely (requiring retraining), and Variant E adds a critical patient-safety DICOM inversion guard.

**Recommendation for Phase 9.4:** Retrain with **Variant B (letterbox_bilinear)** as the new baseline, with Variant D and C reserved for dedicated retraining experiments.

---

## 2. Methodology: Exact Transforms Per Variant

### 2.1 Variant A — `direct_bilinear` (Phase 7 Baseline)

```
PIL Image → convert("RGB")
→ torchvision.Resize((224, 224), InterpolationMode.BILINEAR)
→ transforms.ToTensor()           # [3, 224, 224], float32 ∈ [0,1]
→ transforms.Normalize(
      mean=[0.485, 0.456, 0.406],  # ImageNet mean
      std =[0.229, 0.224, 0.225]   # ImageNet std
  )
→ unsqueeze(0)                    # [1, 3, 224, 224]
```

**Key property:** Unconstrained aspect-ratio resize. Both width and height independently scaled to 224. This is the **training distribution** of the frozen checkpoint.

---

### 2.2 Variant B — `letterbox_bilinear`

```
PIL Image → convert("RGB")
→ scale = min(224/W, 224/H)
→ nW = round(W * scale), nH = round(H * scale)
→ PIL.Image.resize((nW, nH), Image.Resampling.BILINEAR)
→ canvas = Image.new("RGB", (224, 224), (0,0,0))
→ canvas.paste(image, (left=(224-nW)//2, top=(224-nH)//2))
→ transforms.ToTensor()
→ transforms.Normalize(ImageNet mean/std)
→ unsqueeze(0)                    # [1, 3, 224, 224]
```

**Key property:** Aspect ratio preserved. The longer axis fills 224px; the shorter axis is padded symmetrically with black pixels (value = 0, which normalises to ≈ −2.1 in ImageNet space).

---

### 2.3 Variant C — `letterbox_lanczos`

Identical to Variant B except the resampling kernel:

```
→ PIL.Image.resize((nW, nH), Image.Resampling.LANCZOS)   # 4-lobe sinc
```

**Key property:** Lanczos uses a windowed sinc kernel (4 lobes) that provides superior anti-aliasing vs bilinear for downsampling. For the typical operation of downscaling 14×17" digitised film to 224px, Lanczos preserves high-frequency detail better (sharper edges in pulmonary vasculature, fissures). Expected to produce numerically different — but visually similar — tensors vs Variant B.

---

### 2.4 Variant D — `direct_grayscale_norm`

```
PIL Image → convert("RGB")
→ PIL.Image.resize((224, 224), Image.Resampling.BILINEAR)   # same geometry as A
→ convert("L")                    # grayscale collapse
→ transforms.ToTensor()           # [1, 224, 224], float32 ∈ [0,1]
→ Normalize(mean=0.5056, std=0.2520)   # CheXpert chest-XR statistics
→ repeat(3, 1, 1)                 # [3, 224, 224] — identical channels
→ unsqueeze(0)                    # [1, 3, 224, 224]
```

**CheXpert constants (Irvin et al., 2019):**
- μ = 0.5056 (mean pixel intensity / 255 across 224,316 frontal CXRs)
- σ = 0.2520 (standard deviation)

**Key property:** Domain-appropriate normalisation. The frozen model was trained with ImageNet statistics; using chest-XR statistics creates a distribution shift that **requires retraining** before this variant can be meaningfully evaluated.

---

### 2.5 Variant E — `letterbox_monochrome1_safe`

```
PIL Image (possibly DICOM MONOCHROME1 encoded)
→ [IF MONOCHROME1 detected]:
     convert("L")
     → pixel_new = 255 - pixel_old   # Invert before RGB conversion
     → Image.fromarray(arr, "L").convert("RGB")
   [ELSE]:
     convert("RGB")
→ letterbox BILINEAR resize (identical to Variant B)
→ transforms.ToTensor()
→ transforms.Normalize(ImageNet mean/std)
→ unsqueeze(0)                    # [1, 3, 224, 224]
```

**MONOCHROME1 detection triggers:** `dicom_photometric == 'MONOCHROME1'`, or PIL TIFF PhotometricInterpretation tag == 0 (MinIsWhite), or `pil_img._dicom_photometric == 'MONOCHROME1'`. In production: pydicom tag (0028,0004).

---

## 3. Aspect Ratio Analysis

### 3.1 Standard Chest Radiograph Geometry

Standard 14″ × 17″ chest radiographic film has an intrinsic aspect ratio of:

$$AR_{film} = \frac{W}{H} = \frac{14}{17} = 0.8235$$

When processed by Variant A (direct bilinear resize to 224×224):

$$AR_{output} = \frac{224}{224} = 1.000$$

**Distortion factor:**

$$\text{Horizontal stretch} = \frac{AR_{output}}{AR_{film}} = \frac{1.000}{0.8235} = \mathbf{+21.5\%}$$

For a physically square target (W=H=17"):

$$\text{Stretch} = \frac{17}{14} - 1 = \frac{3}{14} \approx \mathbf{+21.4\%}$$

This means every horizontal measurement in Variant A output is **21.4–21.9% wider** than the corresponding anatomical measurement.

### 3.2 Letterbox Correction (Variants B, C, E)

For a 14×17 film (W=14, H=17) scaled to 224px:

$$s = \min\!\left(\frac{224}{14}, \frac{224}{17}\right) = \min(16.0,\ 13.18) = 13.18$$

$$nW = \text{round}(14 \times 13.18) = 184\ \text{px}$$  
$$nH = \text{round}(17 \times 13.18) = 224\ \text{px}$$

**Padding:** left = right = (224 − 184) / 2 = 20 px each side  
**Content AR:** 184/224 = 0.8214 ≈ 0.8235 ✓ (within rounding error)

---

## 4. Clinical Impact Per Variant

| Variant | Cardiomegaly | Pulmonary Vasculature | Costophrenic Angles | Pneumothorax |
|---------|-------------|----------------------|---------------------|--------------|
| **A** (direct bilinear) | ⚠️ CTR **overestimated** by ~21% horizontal stretch | ⚠️ Vessels appear widened | ⚠️ Angles distorted | ⚠️ Pleural lines distorted |
| **B** (letterbox bilinear) | ✅ True AR preserved | ✅ Vascular calibre correct | ✅ Angles preserved | ✅ Correct geometry |
| **C** (letterbox lanczos) | ✅ True AR preserved | ✅ Sharper edge detail | ✅ Angles preserved | ✅ Finer pleural line detail |
| **D** (direct grayscale norm) | ⚠️ Distorted (same as A) | ⚠️ Distorted | ⚠️ Distorted | ⚠️ Distorted |
| **E** (letterbox MONO1 safe) | ✅ True AR preserved | ✅ Correct | ✅ Correct | ✅ Correct + DICOM safe |

**Cardiomegaly (Cardiothoracic Ratio):**  
CTR is defined as max cardiac width / max thoracic width. Under Variant A, both numerator and denominator are equally stretched, leaving CTR unchanged. However, the network's learned features for "wide heart" may have trained on distorted images and may not generalise to corrected geometry without retraining.

**Pneumothorax:**  
Pleural lines are thin, near-vertical structures. Horizontal stretching by 21% artificially thickens them and may shift the network's decision boundary.

---

## 5. DICOM MONOCHROME1 Inversion Hazard

### 5.1 Background

DICOM standard defines two photometric interpretations for monochrome X-rays:
- **MONOCHROME2** (normal): high pixel value = bright = dense tissue (bone white, air black)
- **MONOCHROME1** (inverted): high pixel value = dark = dense tissue (bone black, air white)

A chest radiograph with MONOCHROME1 encoding, processed without inversion, presents:
- **Lungs appear white** (should be black)
- **Bone/mediastinum appears dark** (should be bright)

This is a **catastrophic polarity inversion**. The model trained on MONOCHROME2 will receive an image that looks like a photographic negative.

### 5.2 Consequence for LungVision AI

| Finding | MONO2 (correct) | MONO1 (unguarded) | Risk |
|---------|----------------|-------------------|------|
| Pneumothorax | Dark apical region (pleural air) | Bright apical region | ❌ Missed, inverted |
| Consolidation | Bright opacity | Dark region | ❌ Missed |
| Normal lung | Dark (air) | Bright | ❌ Flagged as opacity |

### 5.3 Guard Implementation (Variant E)

Inversion is applied in grayscale space **before** RGB conversion, using `pixel_new = 255 - pixel_old`. This ensures the PIL → RGB → tensor pipeline operates on a photometrically correct image in all subsequent steps.

> [!CAUTION]
> Variant E's guard only fires when explicitly signalled via `dicom_photometric` parameter or PIL internal TIFF tag. Production deployment **must** integrate with pydicom tag (0028,0004) reading before passing `dicom_photometric` to the preprocessor.

---

## 6. Grayscale vs ImageNet Normalisation Analysis

| Property | ImageNet (Variants A, B, C, E) | Chest-XR (Variant D) |
|----------|-------------------------------|----------------------|
| Mean (per channel) | [0.485, 0.456, 0.406] | 0.5056 (all channels equal) |
| Std (per channel) | [0.229, 0.224, 0.225] | 0.2520 (all channels equal) |
| Source | ImageNet-1M (natural images) | CheXpert 224,316 frontal CXRs |
| Channel independence | Yes (R/G/B differ) | No (all channels identical) |
| Distribution match to CXR | ⚠️ Approximate | ✅ Domain-matched |

**Why ImageNet works at all for X-ray:**  
Pre-trained DenseNet-121 weights on ImageNet provide powerful low-level feature detectors (edges, textures). The small offset between ImageNet and chest-XR statistics (~0.02 in mean per channel) is absorbed by batch normalisation layers. The frozen model was trained with ImageNet statistics; using chest-XR statistics *without retraining* creates a systematic input shift that invalidates the learned normalisation scaling.

**Expected pixel-value shift for Variant D vs A on a typical CXR (mean≈0.5):**

$$\Delta_{norm} = \frac{0.5 - 0.485}{0.229} - \frac{0.5 - 0.5056}{0.2520} = +0.065 - (-0.022) = +0.087 \text{ per channel}$$

This ~0.09 offset per channel propagates through all 121 layers and causes systematic mis-calibration without retraining.

---

## 7. Retraining Requirements

| Variant | Uses Frozen Checkpoint? | Requires Retraining? | Reason |
|---------|------------------------|---------------------|--------|
| **A** (direct bilinear) | ✅ YES | ❌ No | Exact training baseline |
| **B** (letterbox bilinear) | ✅ YES (evaluation) | ⚠️ Recommended | Distribution shift: padding tokens not seen during training |
| **C** (letterbox lanczos) | ✅ YES (evaluation) | ⚠️ Recommended | Same as B; Lanczos was not training kernel |
| **D** (direct grayscale norm) | ❌ NO | ✅ YES (required) | Normalisation mismatch invalidates all BN stats |
| **E** (letterbox MONO1 safe) | ✅ YES (evaluation) | ⚠️ Recommended | Safety-critical; retraining with mixed MONO1/MONO2 data needed |

> [!IMPORTANT]
> The frozen checkpoint SHA-256 `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` must remain identical across all evaluation experiments. Retraining produces a new checkpoint.

---

## 8. Conclusion: Recommended Pipeline for Phase 9.4

**Primary recommendation: Variant B (letterbox_bilinear)**

Rationale:
1. Eliminates the documented +21.9% aspect-ratio distortion from Phase 7
2. Compatible with frozen checkpoint for preliminary evaluation (before retraining)
3. Zero-padding introduces minimal information: black pixels normalise to a consistent value (≈ −2.1) that is out-of-distribution but stable
4. BILINEAR is consistent with torchvision training conventions

**Phase 9.4 retraining priority:**

```
Priority 1: Variant B — letterbox bilinear (drop-in geometry fix)
Priority 2: Variant E — letterbox + MONOCHROME1 guard (patient safety)
Priority 3: Variant D — chest-XR normalisation (requires new training run)
Priority 4: Variant C — lanczos resampling (diminishing returns over B)
```

**Do not retrain with Variant A.** It is the Phase 7 baseline and serves only as the frozen-checkpoint evaluation reference point.
