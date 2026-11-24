# LungVision AI — Clinical Secondary AI Provider Evaluation & Gate Decision

**Evaluation Date:** 2026-11-25  
**Target Role:** Secondary clinical decision-support evidence provider paired with existing 5-model chest radiograph ML pipeline  
**Gate Outcome:** **CLINICAL EXTERNAL PROVIDER DISABLED PENDING COMMERCIAL CONTRACTING, REGULATORY VERIFICATION & SITE VALIDATION** (`provider-independent architecture implemented; mock provider strictly isolated to non-clinical testing`).

---

## 1. General Generative AI Assessment (Gemini API & Vertex AI)

### 1.1 Findings Against Official Documentation & Contractual Terms
1. **Intended Clinical Use Restriction:** Google’s Gemini API Additional Terms of Service (`https://ai.google.dev/gemini-api/terms`) and Generative AI Prohibited Use Policies restrict using standard generative API services *"in clinical practice, to provide medical advice, or in any manner that is overseen by or requires clearance or approval from a medical device regulatory agency."*
2. **Medical Image Understanding Warning:** Google’s multimodal vision documentation warns that general-purpose multimodal models are not suited for clinical radiology interpretation (e.g., X-rays, CT scans) without domain-specific SaMD validation, and safety guardrails/policies restrict clinical diagnostic queries.
3. **Vertex AI Distinction:** Moving from consumer AI Studio keys to Google Cloud Vertex AI addresses enterprise transport, IAM, regional hosting, and HIPAA Business Associate Agreement (BAA) eligibility under executed enterprise agreements—it does **not** grant FDA, CE-MDR, or CDSCO medical-device clearance or validate chest X-ray diagnostic accuracy.
4. **Google HAI-DEF / MedGemma / CXR Foundation:** Google Health AI Developer Foundations (`CXR Foundation`, `MedSigLIP`, `MedGemma`) are distributed under HAI-DEF Terms of Use explicitly stating they are **not clinical-grade out of the box** and require task-specific fine-tuning, external population validation (noting training dataset geographic concentration including US/India cohorts), and independent clinical correlation before clinical deployment.

### 1.2 Architectural Decision for Gemini & Foundation LLMs
- **Prohibited from Clinical Decision Path:** Standard Gemini API / general multimodal LLMs are **REJECTED** as secondary clinical chest X-ray evaluators. They must never generate patient-facing screening assessments or influence clinical comparison results.

---

## 2. Evaluation of Specialized Chest X-Ray Medical AI Providers

| Criterion | Qure.ai (`qXR`) | Lunit (`INSIGHT CXR`) | Annalise.ai (`Annalise Enterprise CXR`) | Google HAI-DEF (`MedGemma` / `CXR Foundation`) | General Gemini API |
|---|---|---|---|---|---|
| **CXR Interpretation Capability** | Multi-finding CXR detection/quantification (30+ findings including pneumothorax, effusion, consolidation, nodule, CTR) | 10–11 major thoracic findings + DualScan normal-flagging & progression | Comprehensive suite (evaluated on up to 124 clinical findings in enterprise versions) | Research foundation embeddings / VLM building blocks | General consumer/developer VLM (not domain radiology model) |
| **Intended Clinical Use** | SaMD radiologist assist / triage / public health TB screening | SaMD computer-assisted detection & acute triage | SaMD clinician/radiologist decision support & prioritization | Non-clinical research & custom fine-tuning developer base | Explicitly NOT intended for clinical use |
| **Regulatory Authorization** | FDA 510(k) clearances (e.g., `qXR-PTX-PE`, `qXR-LN`, `qXR-Detect`), CE-MDR, India CDSCO approved | FDA 510(k) triage clearances, CE-MDR (local CDSCO registration verified per software release) | Multiple FDA 510(k) clearances (CADt triage etc.), CE-MDR (local CDSCO verified per deployment) | None (not cleared SaMD) | None (prohibited under standard terms for SaMD/clinical use) |
| **Independent Validation Studies** | Extensive multi-country peer-reviewed validations (*The Lancet* / *Nature* partner journals / *Radiology* / *The BMJ*) | Extensive peer-reviewed multi-center MRMC & ER triage studies | Landmark multi-reader study published in *The Lancet Digital Health* (July 2021, 124 findings) | Pre-training / research benchmarks only; local clinical validation required | Not clinically validated |
| **API & Interoperability** | Enterprise HTTPS REST API, DICOM/PACS/HL7 connectors, structured JSON + overlays | DICOMweb / PACS & REST enterprise connectors | PACS/RIS DICOM & enterprise API gateways | Vertex AI Model Garden / self-hosted weights | Public REST/SDK (unsuitable) |
| **India Availability & Data Residency** | Strong India presence (on-prem edge appliances, India cloud region, DPDP-aligned hospital contracts) | Enterprise cloud / on-prem deployment (verify AWS/Azure India region & CDSCO license per version) | Enterprise PACS/container deployment (verify local CDSCO & India hosting per contract) | GCP Vertex AI regional endpoints / self-hosted | Standard API lacks India healthcare SaMD B2B controls |
| **Privacy, Retention & Contracting** | Enterprise MSA + DPA / zero unauthorized retention on agreed hospital terms | Commercial MSA + DPA / HIPAA BAA for US PHI | Commercial MSA + DPA / HIPAA BAA for US PHI | GCP BAA possible on Vertex AI; developer assumes full SaMD liability | Standard API unsuitable for clinical PHI |
| **Pricing & Request Limits** | Enterprise SaaS / volume-tiered per-scan contract (`partner@qure.ai`) | Enterprise per-scan or annual cap contract | Enterprise per-scan or site license | Cloud GPU compute / token cost | API quota / per-token (invalid for use case) |
| **Uncertainty & Structured Output** | Returns structured abnormality findings/scores and localization flags | Returns categorical findings, localization, and triage flags | Multi-finding categorical flags with localization | Raw embeddings / unvalidated text logits | Unstructured probabilistic text (hallucination risk) |

*Note on Sources & Scope: Provider descriptions reflect published peer-reviewed studies and official vendor/regulatory announcements inspected during Phase 2 review (`qure.ai`, `lunit.io`, `annalise.ai` / *The Lancet Digital Health* 2021, `fda.gov` 510(k) notices, `ai.google.dev/gemini-api/terms`). Exact live per-scan commercial quotes and current CDSCO device certificate numbers are vendor-proprietary and must be obtained directly during institutional procurement.*

---

## 3. Formal Architecture & Governance Decision

1. **Provider-Independent Abstraction Built:** Implemented `ClinicalImagingProvider` interface (`backend/services/clinical_ai/`) supporting `ProviderRegistry`, `ProviderFactory`, async timeouts, bounded retries, typed exception classification, structured qualitative evidence states (`SUPPORTS`, `DOES_NOT_SUPPORT`, `UNCERTAIN`, `NOT_MENTIONED`, `UNABLE_TO_ASSESS`), and explicit provenance tracking.
2. **Approved Provider Adapter Stub Ready (`ApprovedEnterpriseProvider`):** Configured for mutual-TLS / bearer-token HTTPS JSON integration (targeting India-resident / on-premise enterprise CXR APIs such as Qure.ai `qXR` or Lunit `INSIGHT CXR` once institutional licensing, CDSCO certificate verification, and DPDP/HIPAA DPA/BAA sign-off are completed).
3. **Default Runtime Posture — DISABLED:**
   - `CLINICAL_AI_ENABLED=false` and `CLINICAL_AI_PROVIDER=disabled` by default.
   - Real patient/workstation radiographs are **never** transmitted to any external endpoint unless explicitly enabled with verified enterprise credentials and URL.
   - **`MockClinicalImagingProvider` Isolated:** Strictly blocked from default clinical routes (`CLINICAL_AI_ALLOW_MOCK=false` by default). Even when enabled inside development/automated test harnesses, all mock outputs stamp `is_simulated = true`, `provider_type = "SIMULATED_MOCK"`, and human-visible `"SIMULATED TEST DATA — NOT FOR CLINICAL USE"` provenance so simulated evidence can never impersonate real clinical AI.
