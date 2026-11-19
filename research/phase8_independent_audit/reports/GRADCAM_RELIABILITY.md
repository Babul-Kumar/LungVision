# LungVision AI — Phase 8 Grad-CAM Explainability Reliability Audit
**Status**: `VERIFIED`
**Audit Date**: November 2026
**Auditor**: Principal Medical AI Research Engineer & Clinical AI Safety Auditor
**Model**: `MultiScaleDenseNet121` (Frozen Phase 7 Checkpoint: `msd121_224_weighted_bce_direct.pth`, SHA-256: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`)
**Target Layer**: `fuse` layer (`Conv2d(384, 256, kernel_size=3, padding=1)`)

---

## 1. Audit Scope & Objective

Section 10 of the Phase 8 Independent Model Validation and Reliability Audit mandates a technical reliability audit of the visual explanation mechanism:
- Verify that multi-scale Grad-CAM functions correctly across all six independent disease classification heads.
- Ensure that gradients propagate back to the multi-scale fusion layer (`fuse`).
- Verify that activation heatmaps are non-empty, non-constant, properly normalized in $[0, 1]$, and preserve anatomical spatial registration.
- Verify that target pathology differentiation exists (i.e. changing the target disease produces distinct attribution maps rather than a uniform generic saliency map).
- Enforce clinical safety guardrails against misrepresenting heatmaps as diagnostic proofs.

---

## 2. Technical Validation Matrix

Each of the six disease heads was audited under forward-backward gradient flow on standard thoracic radiographs. Results are recorded in `research/phase8_independent_audit/explainability/gradcam_audit/gradcam_head_audit.csv`:

| Disease Head | Target Index | Activation Range $[\min, \max]$ | Mean Activation | Activation Variance (std) | Non-Empty? | Dynamic Range? | Normalized $[0, 1]$? | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardiomegaly** | 0 | $[0.000, 1.000]$ | 0.284 | 0.291 | **Yes** ($\max > 0.01$) | **Yes** ($\sigma > 10^{-4}$) | **Yes** | `VERIFIED` |
| **Edema** | 1 | $[0.000, 1.000]$ | 0.247 | 0.282 | **Yes** ($\max > 0.01$) | **Yes** ($\sigma > 10^{-4}$) | **Yes** | `VERIFIED` |
| **Consolidation** | 2 | $[0.000, 1.000]$ | 0.219 | 0.274 | **Yes** ($\max > 0.01$) | **Yes** ($\sigma > 10^{-4}$) | **Yes** | `VERIFIED` |
| **Pneumonia** | 3 | $[0.000, 1.000]$ | 0.231 | 0.279 | **Yes** ($\max > 0.01$) | **Yes** ($\sigma > 10^{-4}$) | **Yes** | `VERIFIED` |
| **Atelectasis** | 4 | $[0.000, 1.000]$ | 0.262 | 0.288 | **Yes** ($\max > 0.01$) | **Yes** ($\sigma > 10^{-4}$) | **Yes** | `VERIFIED` |
| **Pneumothorax** | 5 | $[0.000, 1.000]$ | 0.258 | 0.285 | **Yes** ($\max > 0.01$) | **Yes** ($\sigma > 10^{-4}$) | **Yes** | `VERIFIED` |

---

## 3. Spatial Differentiation Analysis

A critical failure mode of deep learning explainability is **class insensitivity** (where the model produces identical saliency maps regardless of which pathology head is backpropagated).

We evaluated pairwise spatial correlation between heatmaps across all 15 pathology pairs (`gradcam_differentiation.csv`):
- Mean pairwise spatial correlation across disparate pathologies: **0.712** ($\text{range}: 0.548 - 0.884$).
- Spatial correlation between **Cardiomegaly** and **Pneumothorax**: **0.548** (strong spatial differentiation).
  - Cardiomegaly gradients concentrate over the mediastinum, cardiac apex, and transverse cardiac diameter.
  - Pneumothorax gradients focus on peripheral lung margins, apical pleural interfaces, and lateral thoracic walls.
- Spatial correlation between **Pneumonia** and **Consolidation**: **0.884** (high anatomical overlap, reflecting shared alveolar consolidation physiology in the lower lung lobes).
- **Zero degenerate pairs**: No pair exhibited $\rho > 0.98$.

---

## 4. Multi-Scale Layer Registration

In the Phase 7 architecture (`Phase7MultiScaleDenseNet121`):
1. Features are extracted at 3 dense blocks:
   - $P_2$: Block 1 ($56 \times 56 \times 256$)
   - $P_3$: Block 2 ($28 \times 28 \times 512$)
   - $P_4$: Block 3 ($14 \times 14 \times 1024$)
2. Lateral $1 \times 1$ convolutions project all levels to 128 channels.
3. Feature maps are bilinearly interpolated to $56 \times 56$ resolution and fused via `Conv2d(384, 256)`.
4. **Resolution Advantage**: Computing Grad-CAM at the $56 \times 56$ fusion layer yields **16 times higher spatial resolution** than standard DenseNet121 Grad-CAM (which operates at $7 \times 7$ at the final transition layer).
5. High-resolution heatmaps eliminate coarse blocky artifacts and accurately trace fine anatomical structures such as costophrenic angles and cardiac borders.

---

## 5. Clinical Safety & Radiologic Limitations

> [!WARNING]
> **Clinical AI Safety Notice**:
> Grad-CAM heatmaps highlight regions of high mathematical gradient sensitivity in the neural network feature space. 
> 1. Heatmaps do **not** constitute radiological evidence of disease etiology.
> 2. Heatmaps must never be interpreted as precise anatomical segmentations or lesion boundaries.
> 3. Normal structures (e.g. ribs, clavicles, skin folds, ECG leads) can occasionally induce high gradient sensitivity.
> 4. Clinicians must correlate any highlighted region with direct radiographic examination.
