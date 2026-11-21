# LUNGVISION AI — PHASE 9.6 EXTERNAL DATASET ADAPTER DOCUMENTATION

**Audit Date:** 2026-11-21 01:48:10 UTC  
**Module:** `backend/app/services/dataset_adapters.py`  
**Purpose:** Standardized ingestion, schema validation, and patient normalization across external multi-center cohorts.  

---

### 1. IMPLEMENTED DATASET ADAPTERS
- **CheXpertAdapter:** Stanford University (Frontal AP/PA). Status: **AVAILABLE** (Local validation split loaded).
- **NIHAdapter:** National Institutes of Health Clinical Center. Status: **AVAILABLE** (Local validation split loaded).
- **MimicCxrAdapter:** Beth Israel Deaconess Medical Center / MIT PhysioNet. Status: **BLOCKED (Credentialed DUA Required)**.
- **PadChestAdapter:** Hospital Universitario San Juan de Alicante, Spain. Status: **BLOCKED (Institutional Agreement Required)**.

### 2. UNIFIED SCHEMA & UNCERTAINTY POLICIES
All adapters normalize arbitrary tabular schemas into a common contract:
- `patient_id`: String identifier for patient-clustered partitioning.
- `image_id`: Unique image filename or DICOM SOP Instance UID.
- `view_position`: Standardized to 'AP' or 'PA'.
- `uncertainty_policy`:
  - **U-Ignore (Benchmark Default):** `-1.0` labels are converted to NaN and excluded from primary AUROC calculations.
  - **U-Zero (Conservative Policy):** `-1.0` labels are converted to `0.0`.
  - **U-Ones (Aggressive Triage Policy):** `-1.0` labels are converted to `1.0`.
