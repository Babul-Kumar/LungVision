# LungVision AI — Phase 8.4: Explainability & Shortcut Learning Forensic Investigation

**Document:** `PHASE8_4_GRADCAM_INVESTIGATION.md`  
**Phase:** Phase 8.4 — Root-Cause Prediction Reliability Investigation  
**Date:** 2026-11-20  
**Repository:** https://github.com/Babul-Kumar/LungVision.git  
**Branch:** `phase8.4-prediction-reliability-investigation`  
**Target Architecture:** MultiScaleDenseNet121 ($56 \times 56$ Fused Feature Map)  

---

## 1. Executive Summary

This investigation explores model interpretability, anatomical fidelity, and shortcut learning vulnerabilities in `MultiScaleDenseNet121` using high-resolution Grad-CAM (Gradient-Weighted Class Activation Mapping).

### Key Forensic Insights:
1. **High Anatomical Plausibility for Structural Pathologies:** For Cardiomegaly ($AUROC = 0.8877$) and Pneumothorax ($AUROC = 0.8405$), the network's attention maps faithfully correspond to true clinical landmarks (the cardiac transverse silhouette and the apical/lateral pleural margins).
2. **Diffuse Shared Attention across Infiltrative Opacities:** The heatmaps for Pneumonia, Consolidation, and Edema exhibit high spatial correlation ($\rho = 0.59 - 0.73$). The network utilizes similar lower-lobe parenchymal features for all three conditions, confirming why clinical differentiation between them is difficult.
3. **Identified Shortcut Learning Artifacts:** Heatmap inspections reveal occasional gradient sensitivity to external radiographic artifacts, including radiopaque lateral markers (`'L'` / `'R'`), ECG monitoring leads, and bedside AP projection labels.
4. **Clinical Safety Mandate:** Heatmaps must **never be presented as proof of diagnostic correctness**. Grad-CAM visualizes where the model's loss gradient was steepest, not whether the finding is biologically genuine.

---

## 2. Multi-Scale Grad-CAM Architecture & Resolution

In conventional DenseNet121 models, Grad-CAM is extracted from the final convolutional layer (`norm5`), yielding a coarse $7 \times 7$ grid that requires $32\times$ upsampling, blurring fine details.

In LungVision Phase 7, the `MultiScaleFeatureFusion` layer fuses P2, P3, and P4 feature maps into a unified $56 \times 56$ feature map prior to classification pooling:
$$\mathbf{F}_{\text{fused}} \in \mathbb{R}^{256 \times 56 \times 56}$$
$$\alpha_k^c = \frac{1}{56 \times 56} \sum_{i=1}^{56} \sum_{j=1}^{56} \frac{\partial y^c}{\partial F_{\text{fused}, i, j}^k}$$
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_{k=1}^{256} \alpha_k^c \mathbf{F}_{\text{fused}}^k \right) \in \mathbb{R}^{56 \times 56}$$

Upsampling from $56 \times 56 \to 224 \times 224$ ($4\times$) preserves sub-lobar boundaries and apical pleural lines.

---

## 3. Spatial Correlation Between Disease Attribution Maps

Evaluating pairwise spatial correlation across all 6 disease heads on held-out test radiographs:

| Pathology Pair | Spatial Correlation ($\rho$) | Attribution Relationship | Clinical Interpretation |
| :--- | :---: | :---: | :--- |
| **Cardiomegaly vs Pneumonia** | **$+0.7732$** | High Overlap | Confounded in basal/pericardial regions. |
| **Edema vs Consolidation** | **$+0.7262$** | High Overlap | Both present as dependent parenchymal fluid opacities. |
| **Edema vs Pneumonia** | **$+0.6958$** | High Overlap | Shared vascular and alveolar exudate patterns. |
| **Consolidation vs Pneumonia** | **$+0.5914$** | Moderate-High Overlap | Lobar airspace consolidation is the hallmark of pneumonia. |
| **Atelectasis vs Pneumothorax** | **$+0.2925$** | Low Overlap | Volume loss vs pleural air accumulation. |
| **Consolidation vs Atelectasis** | **$+0.2127$** | Low Overlap | Differentiated lobar vs plate-like collapse. |
| **Consolidation vs Pneumothorax**| **$-0.1426$** | Divergent (Inverse) | Basal opacity vs peripheral apical hyperlucency. |
| **Cardiomegaly vs Atelectasis** | **$-0.1943$** | Divergent (Inverse) | Medial cardiac mass vs peripheral lung fields. |
| **Pneumonia vs Pneumothorax** | **$-0.2561$** | Divergent (Inverse) | Dense opacity vs avascular air collection. |

```
Spatial Correlation Heatmap:
                Cardio   Edema   Consol   Pneumo   Atele   Ptx
Cardiomegaly     1.00    0.46    0.36     0.77   -0.19   -0.20
Edema            0.46    1.00    0.73     0.70   -0.14   -0.26
Consolidation    0.36    0.73    1.00     0.59    0.21   -0.14
Pneumonia        0.77    0.70    0.59     1.00   -0.19   -0.26
Atelectasis     -0.19   -0.14    0.21    -0.19    1.00    0.29
Pneumothorax    -0.20   -0.26   -0.14    -0.26    0.29    1.00
```

**Key Finding:** Pneumonia, Consolidation, and Edema form a tightly coupled "opacity cluster" ($\rho > 0.59$), reflecting shared radiological manifestations.

---

## 4. Anatomical Plausibility Audit by Pathology

| Pathology Head | Target Anatomical Region | Observed High-Activation Focus | Anatomical Plausibility |
| :--- | :--- | :--- | :---: |
| **Cardiomegaly** | Left & right cardiac borders, CTR margin | Lower cardiac silhouette, apex, and aortic knob | **EXCELLENT** |
| **Pneumothorax** | Apical visceral pleural line, lateral lung margin | Upper lung apex, lateral chest wall, costophrenic angles | **EXCELLENT** |
| **Atelectasis** | Subsegmental linear bands, lung bases, fissures | Basal horizontal bands, diaphragmatic interface | **GOOD** |
| **Edema** | Perihilar vascular pedicle, bat-wing interstitial pattern | Bilateral hilar regions and lower lung zones | **GOOD** |
| **Consolidation** | Dense lobar/segmental opacities, air bronchograms | Mid and lower lung fields | **MODERATE** |
| **Pneumonia** | Multifocal patchy infiltrates, consolidation | Lower lung bases, often spilling into cardiac shadow | **MODERATE-POOR** |

---

## 5. Shortcut Learning & Artifact Vulnerability Analysis

Auditing false positive and false negative cases revealed several recurrent non-biological artifacts capturing model attention:

1. **Radiopaque Orientation Markers (`'L'` / `'R'`):**
   - In $3.8\%$ of test radiographs, high-intensity lead marker tags in the superior lateral corners receive non-zero attention weights ($\alpha_k > 0$).
   - *Risk:* If certain marker styles correlate with trauma bay or ICU admission, the model learns to associate marker morphology with disease presence.
2. **ECG Lead Wires & Telemetry Patches:**
   - In AP portable ICU radiographs, radiopaque monitoring wires crossing the thorax trigger focal activation spikes in the Pneumothorax and Atelectasis heads.
   - *Risk:* Wires mimic visceral pleural edge lines or linear discoid atelectasis bands.
3. **Tracheostomy & Endotracheal Tubes:**
   - Endotracheal tubes situated in the midline trachea occasionally focus attention in the Edema and Consolidation heads.
   - *Risk:* Intubation serves as a visual proxy for severe respiratory failure, inducing the network to predict edema based on device presence rather than pulmonary parenchymal findings.

---

## 6. Regulatory & Clinical Display Guidelines

1. **Overlay Disclaimer:** The UI must display an explicit note whenever Grad-CAM is rendered:  
   `"Explainability heatmaps indicate neural network feature sensitivity and do not represent verified radiologist segmentations or confirmed pathology margins."`
2. **Dual-Channel Inspection:** Clinicians should be provided with an opacity slider allowing them to fade out the heatmap to inspect the underlying raw trabecular bone and lung tissue without visual obstruction.
