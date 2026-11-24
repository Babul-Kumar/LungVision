# LUNGVISION AI 3.1.2 — API CONTRACT AUDIT REPORT
**Target Release:** 3.1.2  
**Component:** REST API & Pydantic Schema Contracts  
**Endpoints Audited:** `POST /api/v1/xray/orchestrate`, `GET /api/v1/model/registry`  
**Audit Date:** 2026-11-24  
**Audit Status:** VERIFIED FIXED  
**Branch:** `feature/lungvision-ai-3.1.2-model-capability-consensus`

---

## 1. EXECUTIVE SUMMARY

The API contract for multi-model thoracic screening has been enhanced to be strictly capability-driven, backward-compatible, and transparent regarding excluded clinical categories.

### Key Schema Enhancements
1. **`XRayOrchestrationResponse`:**
   - `consensus_matrix`: Dictionary mapping each evaluated pathology to its `DiseaseConsensusItem`. In 3.1.2, this dictionary contains **only** the 6 evaluated pathologies (zero `NOT_EVALUATED` entries).
   - `evaluated_diseases`: `List[str]` containing the exact ordered list of evaluated pathologies: `['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax']`.
   - `excluded_capabilities`: `List[Dict[str, str]]` detailing all 8 excluded categories from the 14-disease taxonomy with explicit reasons for exclusion.
   - `model_summary`: `Dict[str, Any]` aggregating executed, succeeded, failed, and eligible model counts.
2. **`OrchestratedModelResult`:**
   - Added `model_type: str`: `'MULTILABEL_DISEASE_CLASSIFIER'` vs `'BINARY_NORMAL_ABNORMAL_CLASSIFIER'`.
   - Added `is_consensus_eligible: bool`: `True` for multi-label classifiers, `False` for binary ResNet-18 models.
   - Added `supported_diseases: List[str]`: Verified pathology labels evaluated by the specific model.
3. **`ModelRegistryEntry`:**
   - Added `model_type`, `is_consensus_eligible`, and `supported_diseases` for complete governance auditability.

---

## 2. API RESPONSE PAYLOAD SPECIFICATION

### 2.1 Complete Response Schema: `POST /api/v1/xray/orchestrate`
```json
{
  "success": true,
  "request_id": "893049b7-b080-4663-8ef2-db712c9bf55d",
  "total_latency_ms": 641.09,
  "models_executed": 5,
  "models_succeeded": 5,
  "models_failed": 0,
  "model_summary": {
    "models_executed": 5,
    "models_succeeded": 5,
    "models_failed": 0,
    "consensus_eligible_models_count": 3,
    "evaluated_pathologies_count": 6,
    "excluded_pathologies_count": 8
  },
  "evaluated_diseases": [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
  ],
  "excluded_capabilities": [
    {
      "disease": "Infiltration",
      "status": "EXCLUDED_FROM_PANEL",
      "reason": "Excluded from active screening panel. No verified multi-label classification head present in loaded production models."
    },
    {
      "disease": "Effusion",
      "status": "EXCLUDED_FROM_PANEL",
      "reason": "Excluded from active screening panel. No verified multi-label classification head present in loaded production models."
    },
    {
      "disease": "Nodule",
      "status": "EXCLUDED_FROM_PANEL",
      "reason": "Excluded from active screening panel. No verified multi-label classification head present in loaded production models."
    },
    {
      "disease": "Mass",
      "status": "EXCLUDED_FROM_PANEL",
      "reason": "Excluded from active screening panel. No verified multi-label classification head present in loaded production models."
    },
    {
      "disease": "Emphysema",
      "status": "EXCLUDED_FROM_PANEL",
      "reason": "Excluded from active screening panel. No verified multi-label classification head present in loaded production models."
    },
    {
      "disease": "Fibrosis",
      "status": "EXCLUDED_FROM_PANEL",
      "reason": "Excluded from active screening panel. No verified multi-label classification head present in loaded production models."
    },
    {
      "disease": "Pleural_Thickening",
      "status": "EXCLUDED_FROM_PANEL",
      "reason": "Excluded from active screening panel. No verified multi-label classification head present in loaded production models."
    },
    {
      "disease": "Hernia",
      "status": "EXCLUDED_FROM_PANEL",
      "reason": "Excluded from active screening panel. No verified multi-label classification head present in loaded production models."
    }
  ],
  "consensus_matrix": {
    "Cardiomegaly": {
      "disease": "Cardiomegaly",
      "eligible_models_count": 3,
      "positive_models_count": 0,
      "agreement_score": 0.0,
      "mean_probability": 0.0084,
      "consensus_status": "CONCURRENCE_NEGATIVE",
      "contributing_models": { ... },
      "clinical_significance": "NONE",
      "narrative_summary": "Unanimous Negative (0/3 models): No evidence of Cardiomegaly detected. Mean probability: 0.8%."
    },
    ...
  },
  "summary": {
    "primary_consensus_findings": [],
    "additional_findings": [],
    "disagreements": [],
    "concurrence_negatives": [
      "Cardiomegaly",
      "Edema",
      "Consolidation",
      "Pneumonia",
      "Atelectasis",
      "Pneumothorax"
    ],
    "normal_study_probability": 0.667,
    "overall_clinical_status": "NORMAL: Unanimous Multi-Model Negative Concurrence",
    "patient_friendly_summary": "All independent AI models concurred that no significant thoracic abnormalities were detected in this radiograph. The heart size, lung fields, and pleural spaces appear normal within standard screening parameters.",
    "doctor_technical_summary": "MULTI-MODEL SYNTHESIS REPORT\nEvaluated Models: 5 (MultiScaleDenseNet121, MultiScaleDenseNet121, DenseNet121, ResNet18, ResNet18)\nPrimary Consensus Pathologies: None\nIsolated / Split Findings: None\nUnanimous Negatives: 6/6 evaluated pathologies cleared\nBinary ResNet-18 Normal/Abnormal Agreement: 2/2 Abnormal votes\nStudy Risk Classification: NORMAL: Unanimous Multi-Model Negative Concurrence (Est. Normal Probability: 66.7%)"
  }
}
```

---

## 3. BACKWARD COMPATIBILITY ANALYSIS

1. **`consensus_matrix` Dictionary Structure:** Retained as `Dict[str, DiseaseConsensusItem]`. Clients expecting a dictionary of diseases can still index directly via `consensus_matrix["Cardiomegaly"]`. Clients iterating over keys now naturally receive only the evaluated pathologies.
2. **`evaluated_diseases` List:** Added as an optional/default field. Provides an explicit array for UI loops without requiring dictionary iteration.
3. **`excluded_capabilities` List:** Added as an optional/default field. Consumers that do not inspect it will ignore it; audit consumers can parse it to display governance boundaries.
4. **Zero Breaking Changes:** No existing fields were removed or had their types modified.
