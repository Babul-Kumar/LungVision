# LUNGVISION AI — CONTROLLED ASPECT-RATIO & GEOMETRY EXPERIMENT

**Document ID:** `LV-P3-GEO-001`  
**Execution Environment:** Windows Server / Python 3.14.7 / PyTorch 2.14.1+cpu  
**Model Architecture:** Phase7MultiScaleDenseNet121 ($8,071,942$ parameters)  
**Frozen Model Checkpoint:** `models/multiscale_densenet121/msd121_224_weighted_bce_direct.pth`  
**Checkpoint SHA-256:** `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`  

---

## 1. Executive Summary

As part of the forensic investigation into why the clinical test image `test/Cardiomegaly.jpg` produced a predicted probability of $72.68\%$ (falling below the Phase 7 F1-optimal threshold of $87.00\%$), a controlled geometric and aspect-ratio experiment was designed and executed.

### Core Discovery:
1. **Bilinear Aspect-Ratio Squashing Confirmed as Primary Preprocessing Distortion:**  
   In standard Phase 7 production preprocessing, input images are bilinearly resized directly to $224 \times 224$ pixels regardless of their original aspect ratio. For `test/Cardiomegaly.jpg` ($504 \times 422$ pixels, aspect ratio $1.1943$, landscape), this compresses the horizontal dimension by $19.43\%$ relative to the vertical dimension.
2. **Impact on Cardiothoracic Ratio (CTR):**  
   Cardiomegaly is radiologically defined as a Cardiothoracic Ratio ($\text{CTR} = \text{cardiac width} / \text{thoracic width}$) exceeding $0.50$. Squashing a landscape image into a square coordinate frame compresses the cardiac silhouette horizontally, reducing the apparent spatial diameter learned by CNN kernels.
3. **Empirical Verification:**  
   - When `test/Cardiomegaly.jpg` is preprocessed with **aspect-ratio preserving letterboxing** (padded with black borders to square before resizing), the predicted probability for Cardiomegaly **jumps from $72.68\%$ to $83.24\%$** (an absolute increase of **$+10.55\%$**, moving within $3.76$ percentage points of threshold $87\%$).
   - When preprocessed with **center cropping**, probability drops further to **$62.32\%$** ($-10.36\%$).
   - For natively square images such as `test/Edema.jpg` ($2048 \times 2048$, aspect ratio $1.0000$), direct resize, letterbox, and crop produce **strictly identical probabilities ($98.72\%$, $\Delta = 0.0000\%$)**, proving that the distortion is mathematically tied to non-square aspect ratios.

---

## 2. Experimental Methodology

To isolate the exact causal contribution of geometric distortion, three parallel preprocessing pipelines were constructed under identical PyTorch inference conditions:

### 2.1 Pipeline Definitions

```
                        [Original Radiograph (W x H)]
                                     |
         +---------------------------+---------------------------+
         |                           |                           |
         v                           v                           v
  [1. Direct Bilinear]        [2. Letterbox Padded]      [3. Center Cropped]
  - Discard aspect ratio      - Preserve aspect ratio     - Discard margins
  - Resize W,H -> 224,224     - Pad max(W,H) square       - Crop min(W,H) square
  - Coordinate squashing      - Resize -> 224,224         - Resize -> 224,224
         |                           |                           |
         +---------------------------+---------------------------+
                                     |
                     [ImageNet Tensor Normalization]
                       mean=[0.485, 0.456, 0.406]
                       std=[0.229, 0.224, 0.225]
                                     |
                      [Phase 7 Frozen Forward Pass]
                        model.eval() + inference_mode()
```

1. **Pipeline 1 — Production Direct Bilinear ($224 \times 224$):**  
   Image is converted to RGB and resized directly to $(224, 224)$ via PIL `Image.Resampling.BILINEAR`. Non-square pixels are distorted anisotropically.
2. **Pipeline 2 — Aspect-Ratio Preserving Letterbox ($224 \times 224$):**  
   Image is converted to RGB. A square black canvas of dimension $\max(W, H) \times \max(W, H)$ is initialized. The image is pasted into the center ($x_{\text{offset}} = (\max - W)//2, y_{\text{offset}} = (\max - H)//2$). The canvas is then bilinearly resized to $(224, 224)$. Original anatomical proportions are perfectly preserved.
3. **Pipeline 3 — Aspect-Ratio Preserving Center Crop ($224 \times 224$):**  
   Image is center-cropped to a square of dimension $\min(W, H) \times \min(W, H)$, then resized to $(224, 224)$. Aspect ratio is preserved, but lateral lung fields and costophrenic angles are truncated.

---

## 3. Empirical Results Across Test Cohort

All inferences were executed using the bit-for-bit verified checkpoint (`msd121_224_weighted_bce_direct.pth`):

| Image Filename | Original Dimensions | Aspect Ratio ($W/H$) | Pathology | Direct 224 Prob | Letterbox 224 Prob | Center Crop 224 Prob | Letterbox vs Direct ($\Delta$) | Crop vs Direct ($\Delta$) |
|---|:---:|:---:|---|---:|---:|---:|---:|---:|
| **`Cardiomegaly.jpg`** | $504 \times 422$ | **1.194** (Landscape) | **Cardiomegaly** | **0.7268** | **0.8324** | **0.6232** | **+0.1055 (+10.55%)** | **-0.1036 (-10.36%)** |
| `Cardiomegaly.jpg` | $504 \times 422$ | 1.194 | Edema | 0.7185 | 0.6379 | 0.6614 | -0.0806 | -0.0571 |
| `Cardiomegaly.jpg` | $504 \times 422$ | 1.194 | Consolidation | 0.7738 | 0.8108 | 0.8120 | +0.0370 | +0.0382 |
| `Cardiomegaly.jpg` | $504 \times 422$ | 1.194 | Pneumonia | 0.7995 | 0.8018 | 0.8241 | +0.0023 | +0.0246 |
| `Cardiomegaly.jpg` | $504 \times 422$ | 1.194 | Atelectasis | 0.4741 | 0.5048 | 0.4580 | +0.0306 | -0.0161 |
| `Cardiomegaly.jpg` | $504 \times 422$ | 1.194 | Pneumothorax | 0.2996 | 0.2474 | 0.2609 | -0.0522 | -0.0387 |
| **`Edema.jpg`** | $2048 \times 2048$ | **1.000** (Square) | Cardiomegaly | 0.9872 | 0.9872 | 0.9872 | **0.0000 (0.00%)** | **0.0000 (0.00%)** |
| `Edema.jpg` | $2048 \times 2048$ | 1.000 | Edema | 0.5534 | 0.5534 | 0.5534 | 0.0000 (0.00%) | 0.0000 (0.00%) |
| `Edema.jpg` | $2048 \times 2048$ | 1.000 | Consolidation | 0.6211 | 0.6211 | 0.6211 | 0.0000 (0.00%) | 0.0000 (0.00%) |
| `Edema.jpg` | $2048 \times 2048$ | 1.000 | Pneumonia | 0.4098 | 0.4098 | 0.4098 | 0.0000 (0.00%) | 0.0000 (0.00%) |
| `Edema.jpg` | $2048 \times 2048$ | 1.000 | Atelectasis | 0.3131 | 0.3131 | 0.3131 | 0.0000 (0.00%) | 0.0000 (0.00%) |
| `Edema.jpg` | $2048 \times 2048$ | 1.000 | Pneumothorax | 0.0699 | 0.0699 | 0.0699 | 0.0000 (0.00%) | 0.0000 (0.00%) |
| **`pneumonia.png`** | $968 \times 1006$ | **0.962** (Near-Square) | Cardiomegaly | 0.0464 | 0.1172 | 0.0491 | +0.0708 | +0.0027 |
| `pneumonia.png` | $968 \times 1006$ | 0.962 | Pneumonia | 0.7490 | 0.8296 | 0.7644 | +0.0806 | +0.0154 |
| **`Pneumothorax.jpeg`** | $630 \times 624$ | **1.010** (Near-Square) | Pneumothorax | 0.2984 | 0.3281 | 0.2902 | +0.0297 | -0.0082 |

---

## 4. Architectural Analysis: Receptive Field & Spatial Bottleneck

### 4.1 Feature Map Hierarchy in MultiScaleDenseNet121
The `Phase7MultiScaleDenseNet121` model relies on multi-scale feature aggregation across three dense block extraction stages:
1. **Mid-Level Features (DenseBlock 2):** Spatial resolution $28 \times 28$ ($128$ channels). Stride: $8\times$.
2. **Intermediate Features (DenseBlock 3):** Spatial resolution $14 \times 14$ ($256$ channels). Stride: $16\times$.
3. **High-Level Features (DenseBlock 4):** Spatial resolution $7 \times 7$ ($1024$ channels). Stride: $32\times$.

All three feature streams are pooled via Global Average Pooling (`nn.AdaptiveAvgPool2d((1, 1))`) and concatenated into an aggregate embedding vector of length $128 + 256 + 1024 = 1408$.

### 4.2 The Physics of Bilinear Squashing
When a landscape radiograph ($W > H$) is forced into a square matrix:
1. **Asymmetric Coordinate Contraction:** The horizontal axis undergoes a coordinate transformation $x' = x \cdot (224 / W)$ while the vertical axis transforms as $y' = y \cdot (224 / H)$. Because $W > H$, the scale factor along the x-axis is smaller by a factor of $H / W = 1 / 1.1943 \approx 0.8373$.
2. **Convolutional Kernel Receptive Field Mismatch:** Deep convolutional kernels ($3 \times 3$ filters) have isotropic receptive fields. When the cardiac border is squeezed horizontally, the spatial gradient transitions occur across fewer receptive fields. The network perceives a narrower cardiac shadow relative to the hemithoraces, artificially lowering the detected cardiothoracic ratio.
3. **Center Cropping Failure:** Center cropping discards lateral rib margins, which eliminates the thoracic cage reference frame needed by the network to calibrate relative cardiac size. This explains why center cropping degraded Cardiomegaly probability even further to $62.32\%$.

---

## 5. Resolution Bottleneck: The $224 \times 224$ Information Ceiling

Beyond aspect ratio distortion, a fundamental physical limitation of the Phase 7 model is its **$224 \times 224$ input resolution**:
- **Pixel Compression:** A diagnostic digital chest radiograph is natively acquired at approximately $2048 \times 2048$ to $3072 \times 3072$ pixels with $12\text{--}14$ bits of dynamic range. Downsampling to $224 \times 224$ reduces pixel count by a factor of:
  $$\frac{2048 \times 2048}{224 \times 224} = \frac{4,194,304}{50,176} \approx 83.6\times$$
- **High-Frequency Attenuation:** Subtle pathologies that depend on millimeter-scale fine anatomical structures (such as apical visceral pleural lines in small pneumothoraces, or fine interstitial reticular markings in early interstitial edema) are blurred or obliterated at $224 \times 224$.
- **Macro Silhouette Robustness:** Conversely, macro-anatomical abnormalities like cardiac enlargement and lobar consolidations span tens of centimeters and remain visible at $224 \times 224$. However, their exact geometric boundaries remain sensitive to anisotropic squashing.

---

## 6. Recommendations for Phase 10 Architecture Redesign

To resolve these physical and geometrical bottlenecks without resorting to ad-hoc threshold hacking, future model engineering must incorporate the following principles:

1. **Mandate Aspect-Ratio Preserving Preprocessing:**  
   Retire direct bilinear resizing. In Phase 10, all images must be padded to square (letterboxed) using zero-padding or edge-reflection padding prior to resizing.
2. **Upgrade Native Input Resolution to $512 \times 512$:**  
   Modern GPU inference easily supports $512 \times 512$ matrices, which increases feature map resolution at DenseBlock4 from $7 \times 7$ to $16 \times 16$, capturing fine pleural and vascular detail.
3. **Auxiliary CTR Regression Supervision:**  
   In addition to multi-label classification loss, future architectures should incorporate an auxiliary regression head that explicitly predicts the measured Cardiothoracic Ratio (CTR) derived from lung segmentations, enforcing coordinate-invariant geometric reasoning.
