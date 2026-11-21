# LungVision AI — Phase 9.7.2 Model Routing & Inference Audit

**Audit Date**: November 2026  
**Status**: `VERIFIED & REPRODUCIBLE`  
**Governance Framework**: Strict Fail-Closed Inference Routing & Multi-Label Transparency  

---

## 1. Executive Summary

Phase 9.7.1 identified that the production application suffered from dual-endpoint routing ambiguity and severe threshold asymmetry between Atelectasis and Consolidation/Pneumonia. In Phase 9.7.2, we executed full architectural remediation without modifying or retraining either frozen model:

1. **Explicit Model Registry**:
   Replaced implicit conditional checks in `xray_service.py` with an authoritative `ModelConfiguration` registry in `backend/app/core/model_registry.py`.
   Canonical models:
   - `lungvision_phase7_msd121_224_direct` (MultiScale DenseNet121, 8,071,942 parameters, SHA-256: `7dc735ee00d9e57e...`)
   - `densenet121_nih_6disease` (DenseNet121 NIH, 6,959,750 parameters, SHA-256: `8d3690cd0438587a...`)
   Any unrecognized model identifier is strictly rejected with **HTTP 400 Bad Request** (fail-closed, no silent fallback).

2. **Operating Point Separation**:
   Enforced strict separation between operating thresholds:
   - Phase 7 MultiScale: `operating_point_A_f1_optimal` (default), `operating_point_B_balanced_youden`, `operating_point_C_high_sensitivity`, `operating_point_standard_050`.
   - DenseNet121 NIH: `legacy_nih_default` (default), `operating_point_standard_050`.
   Operating points are strictly validated against model compatibility.

3. **Inference Response Transparency**:
   Expanded `XRayMultiLabelResponse` to return all 12 required transparency fields:
   `request_id`, `model_id`, `checkpoint_hash`, `operating_point_id`, `preprocessing_id`, `calibration_id`, `class_names`, `raw_logits`, `raw_probabilities`, `calibrated_probabilities`, `thresholds`, `predicted_labels`.

4. **Dynamic Frontend Rendering**:
   Refactored `DoctorResearcherXRayView.tsx` and `XrayPage.tsx`:
   - Added an explicit **Operating Point** selector dropdown.
   - Reflected the selected model and operating point directly on the Analyze action button.
   - Replaced static class rendering loops with dynamic mapping driven exclusively by the backend-returned `class_names`.
   - Surfaced signed decision margins ($p_i - \theta_i$) and confidence separations in probability bars and evaluation tables.

---

## 2. End-to-End Routing Flowchart

```mermaid
flowchart TD
    UI[Frontend User Interface] -->|Selects Model & Operating Point| Dropdown[XrayPage.tsx Dropdowns]
    Dropdown -->|POST /api/v1/xray/predict| API[FastAPI xray.py Endpoint]
    API -->|Validates model_id & operating_point| Registry[model_registry.py: resolve_model_configuration]
    Registry -->|Valid ID| Service[xray_service.py: predict_multilabel]
    Registry -->|Unknown ID| Reject[HTTP 400 Bad Request: Unknown Model]
    Service -->|Resolves Preprocessing| Preproc[preprocessing.py: phase7_direct vs nih_baseline]
    Service -->|Resolves Weights| Loader[model_loader.py: msd121_224 vs densenet121_nih]
    Service -->|Forward Pass| Forward[PyTorch Model Inference: eval mode]
    Forward -->|Raw Logits| Sigmoid[Independent Sigmoid: torch.sigmoid]
    Sigmoid -->|Raw Probabilities| Calib[Calibration Manager: Operating Point Thresholds]
    Calib -->|Signed Decision Margin| Margin[p_i - theta_i Calculation]
    Margin -->|Populates 12 Transparency Fields| Response[XRayMultiLabelResponse JSON]
    Response -->|Renders via dynamic class_names| FrontView[DoctorResearcherXRayView.tsx]
```

---

## 3. Checkpoint Cryptographic Ledger

| Model Entity | Checkpoint File | Canonical ID | Expected SHA-256 | Verified SHA-256 | Param Count | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 7 MultiScale** | `msd121_224_weighted_bce_direct.pth` | `lungvision_phase7_msd121_224_direct` | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` | `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23` | 8,071,942 | **PASS (IMMUTABLE)** |
| **DenseNet121 NIH** | `densenet121_nih_best.pth` | `densenet121_nih_6disease` | `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` | `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af` | 6,959,750 | **PASS (IMMUTABLE)** |

---

## 4. Software Layer Conformance Audit

| Layer | Component | Verified Implementation | Compliance |
| :--- | :--- | :--- | :--- |
| **Frontend Selectors** | `XrayPage.tsx` | Explicit dropdowns for Model and Operating Point; Analyze button displays exact target | PASS |
| **Frontend Rendering** | `DoctorResearcherXRayView.tsx` | Driven strictly by `response.class_names`; displays logits, thresholds, and signed margins | PASS |
| **API Transport** | `xrayApi.ts` & `xray.py` | Sends `model_id` and `operating_point` via multipart/form-data; receives full transparency payload | PASS |
| **Registry Validation** | `model_registry.py` | Strict dictionary lookup with alias resolution; rejects invalid models with HTTP 400 | PASS |
| **Inference Service** | `xray_service.py` | Resolves model-specific preprocessing, checkpoint, and operating point without silent fallback | PASS |
| **Prediction Engine** | `prediction_engine.py` | Returns raw logits, raw probabilities, calibrated probabilities, and operating point ID | PASS |
| **Model Loader** | `model_loader.py` | Lazy-loads checkpoints on demand; verifies parameter counts and states | PASS |
| **Deterministic Forward** | PyTorch Runtime | Tested across 5 repeated runs: $\Delta_\text{logits} = 0.0$ | PASS |
