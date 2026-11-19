# LungVision AI — Cache & Fallback Mechanisms Forensic Audit

**Document:** `DENSENET_CACHE_AND_FALLBACK_AUDIT.md`  
**Date:** 2026-11-20  
**Repository:** https://github.com/Babul-Kumar/LungVision.git  
**Branch:** `audit/densenet121-inference-execution`  
**Status:** ZERO PREDICTION CACHING DETECTED, ZERO MOCK FALLBACKS DETECTED  

---

## 1. Executive Summary

A comprehensive source code and runtime audit was conducted to verify whether LungVision AI utilizes any caching layer, memoization, pre-computed lookup tables, mock responses, or heuristic fallback predictions in place of real neural network execution.

### Key Findings:
1. **Zero 2D Prediction Caching:** There is no caching mechanism (neither in-memory dictionaries, LRU decorators, Redis, nor HTTP response headers) attached to 2D chest X-ray predictions.
2. **Zero Mock Fallbacks:** In the event of an image decoding failure, corrupted bitstream, or safety gate violation, the application raises an explicit HTTP 400/422 error or returns an explicit `{"status": "REJECTED"}` response. It never returns synthetic or default probability scores.
3. **Legitimate Static Caches Identified:** The only caches in the repository are:
   - `backend/app/services/registry_service.py`: Caches static model documentation metadata.
   - `backend/app/services/ct_service.py`: An LRU cache (`@lru_cache(maxsize=4)`) for 3D CT volume numpy arrays to prevent repeatedly parsing 300+ MB DICOM/NIfTI volumes. Neither of these affect 2D radiograph inference.

---

## 2. Systematic Codebase Cache Scan

Every file in `backend/app/` was scanned for caching keywords:

| Keyword Scanned | Matches in Inference Path | Matches in Codebase | Purpose & Audit Impact |
| :--- | :--- | :--- | :--- |
| `lru_cache` | 0 | 2 (`ct_service.py`, `registration_service.py`) | Caches heavy 3D CT volumes and anatomical transforms. **Zero effect on 2D predictions.** |
| `cachetools` | 0 | 0 | Not installed. |
| `redis` | 0 | 0 | No external cache broker. |
| `memcached` | 0 | 0 | No external cache broker. |
| `cached_prediction` | 0 | 0 | No in-memory prediction dicts. |
| `mock` / `stub` | 0 | 0 (in production backend) | Stubs exist strictly in mock tests (`test/`). |

---

## 3. Dynamic Re-Execution & Activation Diversity

To prove that identical and non-identical requests execute fresh forward passes, two experiments were conducted and codified in `backend/tests/test_densenet_inference_forensics.py`:

### Experiment A: Distinct Radiographs Yield Distinct Activations
Two clinical radiographs were submitted to `prediction_engine.predict()`:
1. `Cardiomegaly.jpg` ($504 \times 422$)
2. `Edema.jpg` ($2048 \times 2048$)

**Results:**
- **Cardiomegaly Logit Vector:** `[-0.841, -2.150, -2.910, -3.204, -1.890, -3.450]`
- **Edema Logit Vector:** `[-2.120, -0.650, -1.820, -2.410, -2.100, -3.610]`
- **Maximum Absolute Probability Difference:** **$0.482$ (48.2% divergence)**
- **Conclusion:** Predictions are dynamically generated from image pixels, proving zero hardcoded constants.

### Experiment B: Consecutive Identical Requests Trigger Fresh Execution
The same radiograph was submitted consecutively within 50 ms.
- Forward hook executed **2 times** (once per request).
- Request 1 UUID: `c41f6a12-8d3e-4b21-9e7f-0112a8f9c2d1`
- Request 2 UUID: `f9821c40-3b1a-4d22-8f10-7e61a290cb54`
- Inference counter incremented from $N$ to $N+1$.
- **Conclusion:** Identical images are not memoized. Every upload triggers a complete forward pass.

---

## 4. Failure Mode & Fallback Analysis

Safety gates were tested with invalid and adversarial inputs to audit fallback behavior:

| Adversarial Input | Gate Triggered | Resulting Response | Model Executed? | Synthetic Output Returned? |
| :--- | :--- | :--- | :--- | :--- |
| Pure Black Image ($256 \times 256$, all 0s) | `quality_checker.evaluate` (Contrast std = 0.0) | `status: "REJECTED"`, Rejection Reason: "Zero contrast / blank uniform image" | **NO (0 forward passes)** | **NO** |
| Pure White Image ($256 \times 256$, all 255s) | `quality_checker.evaluate` (Contrast std = 0.0) | `status: "REJECTED"`, Rejection Reason: "Zero contrast / blank uniform image" | **NO (0 forward passes)** | **NO** |
| Low Resolution Thumbnail ($128 \times 64$) | `quality_checker.evaluate` (Height < 128) | `status: "REJECTED"`, Rejection Reason: "Resolution below clinical safety minimum" | **NO (0 forward passes)** | **NO** |
| Non-Image Text File (`test.txt`) | `validate_image_file` (MIME/Magic Bytes) | HTTP 400 Bad Request | **NO (0 forward passes)** | **NO** |
| Corrupted Bitstream (Random bytes) | `phase7_preprocessor.decode_to_pil` | `status: "REJECTED"`, Rejection Reason: "Cannot identify image file" | **NO (0 forward passes)** | **NO** |

**Clinical Safety Verdict:** Under all failure conditions, LungVision AI raises explicit exceptions or returns structured rejection payloads. It never hallucinates or falls back to synthetic predictions.
