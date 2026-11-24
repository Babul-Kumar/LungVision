# LUNGVISION AI 3.1.2 — CONSENSUS ENGINE AUDIT REPORT
**Target Release:** 3.1.2  
**Component:** Multi-Model Consensus Engine (`backend/app/services/consensus_engine.py`)  
**Audit Date:** 2026-11-24  
**Audit Status:** VERIFIED FIXED  
**Branch:** `feature/lungvision-ai-3.1.2-model-capability-consensus`

---

## 1. OBJECTIVE & EXECUTIVE SUMMARY

The Consensus Engine synthesizes independent neural network classifications to compute mathematical agreement across multiple diverse architectures.

In LungVision AI 3.0 and 3.1, the engine had two critical mathematical and clinical flaws:
1. **Synthetic Unsupported Rows:** The engine iterated unconditionally over all 14 diseases in `CANONICAL_14_DISEASES`. When zero models evaluated an unsupported disease ($N_d = 0$), it artificially injected a row with `consensus_status="NOT_EVALUATED"`.
2. **Hardcoded Totals:** The technical synthesis narrative hardcoded `/14 pathologies cleared`, despite only 6 diseases being evaluated.

In LungVision AI 3.1.2, the Consensus Engine has been completely overhauled to be strictly **capability-driven**. Only pathologies genuinely evaluated by active, eligible multi-label disease classifiers are computed. Zero synthetic or dummy rows are created.

---

## 2. MATHEMATICAL CONSENSUS SPECIFICATION

### 2.1 Model Eligibility Filtering
For any pathology $d$, the set of eligible models is strictly defined as:
$$\mathcal{M}_{\text{eligible}}(d) = \left\{ m \in \mathcal{M}_{\text{active}} \;\middle|\; \text{status}(m) = \text{SUCCESS} \;\land\; \text{is\_consensus\_eligible}(m) = \text{True} \;\land\; d \in \text{predictions}(m) \right\}$$

- **Binary Classifier Exclusion:** ResNet-18 models (`original_resnet18`, `blur_augmented_resnet18`) have `model_type="BINARY_NORMAL_ABNORMAL_CLASSIFIER"` and `is_consensus_eligible=False`. They are **strictly excluded** from $\mathcal{M}_{\text{eligible}}(d)$ for all individual diseases.
- **Fault Isolation:** Any model that fails during inference ($\text{status}=\text{FAILED}$) is excluded from both numerator and denominator.
- **Disease Isolation:** If a model does not possess a verified classification head for disease $d$, it is excluded from $\mathcal{M}_{\text{eligible}}(d)$.

### 2.2 Denominator & Agreement Score
For each evaluated pathology $d$ where $N_d = |\mathcal{M}_{\text{eligible}}(d)| > 0$:
$$\text{PositiveVotes}(d) = \sum_{m \in \mathcal{M}_{\text{eligible}}(d)} \mathbb{I}[p_{m, d} \ge \tau_{m, d}]$$
$$\text{AgreementScore}(d) = \frac{\text{PositiveVotes}(d)}{N_d}$$
$$\text{MeanProbability}(d) = \frac{1}{N_d} \sum_{m \in \mathcal{M}_{\text{eligible}}(d)} p_{m, d}$$

### 2.3 Consensus Status Decision Logic
$$\text{Status}(d) = \begin{cases}
\text{PRIMARY\_CONSENSUS} & \text{if } \text{AgreementScore}(d) \ge 0.66 \\
\text{CONCURRENCE\_NEGATIVE} & \text{if } \text{AgreementScore}(d) = 0.00 \\
\text{ADDITIONAL\_FINDINGS} & \text{if } 0 < \text{AgreementScore}(d) < 0.66 \;\land\; \exists m: p_{m, d} \ge 0.60 \\
\text{DISAGREEMENT} & \text{if } 0 < \text{AgreementScore}(d) < 0.66 \;\land\; \forall m: p_{m, d} < 0.60
\end{cases}$$

- **Zero Tolerance for Fake Negatives:** If $N_d = 0$, disease $d$ is **omitted** from the consensus matrix. It is NEVER recorded as negative, zero, or un-evaluated.

---

## 3. AUDIT OF CODE MODIFICATIONS

### 3.1 Removal of Hardcoded 14-Disease Iteration
```python
# PREVIOUS FLAWED IMPLEMENTATION:
for disease in CANONICAL_14_DISEASES:
    ...
    if n_eligible == 0:
        consensus_matrix[disease] = DiseaseConsensusItem(
            disease=disease,
            eligible_models_count=0,
            positive_models_count=0,
            agreement_score=0.0,
            mean_probability=0.0,
            consensus_status="NOT_EVALUATED",
            contributing_models={},
            clinical_significance="NONE",
            narrative_summary=f"{disease} is not evaluated by current active screening models (requires extended classifier)."
        )
        continue

# 3.1.2 CORRECTED CAPABILITY-DRIVEN IMPLEMENTATION:
active_multilabel_models = {
    m_id: res for m_id, res in model_results.items()
    if res.status == "SUCCESS"
    and res.predictions
    and getattr(res, "is_consensus_eligible", True)
    and getattr(res, "model_type", "MULTILABEL_DISEASE_CLASSIFIER") == "MULTILABEL_DISEASE_CLASSIFIER"
}

if active_multilabel_models:
    diseases_to_evaluate = [
        d for d in SUPPORTED_DISEASES
        if any(d in res.predictions for res in active_multilabel_models.values())
    ]
else:
    diseases_to_evaluate = []

for disease in diseases_to_evaluate:
    ...
    if n_eligible == 0:
        continue  # ZERO synthetic NOT_EVALUATED rows
```

### 3.2 Dynamic Technical Narrative
```python
# PREVIOUS HARDCODED STRING:
f"Unanimous Negatives: {len(concurrence_negatives)}/14 pathologies cleared\n"

# 3.1.2 CORRECTED DYNAMIC STRING:
eval_count = len(consensus_matrix)
cleared_text = (
    f"{len(concurrence_negatives)}/{eval_count} evaluated pathologies cleared"
    if eval_count > 0 else "0 evaluated pathologies"
)
doctor_narrative = (
    f"MULTI-MODEL SYNTHESIS REPORT\n"
    f"Evaluated Models: {len(active_all_models)} ({', '.join(res.architecture for res in active_all_models.values())})\n"
    f"Primary Consensus Pathologies: {', '.join(primary_findings) if primary_findings else 'None'}\n"
    f"Isolated / Split Findings: {', '.join(additional_findings + disagreements) if (additional_findings or disagreements) else 'None'}\n"
    f"Unanimous Negatives: {cleared_text}\n"
    f"Binary ResNet-18 Normal/Abnormal Agreement: {binary_abnormal_votes}/{binary_total_votes} Abnormal votes\n"
    f"Study Risk Classification: {overall_status} (Est. Normal Probability: {round(normal_prob * 100, 1)}%)"
)
```

---

## 4. VERIFICATION EVIDENCE

### 4.1 Automated Test Verification
Ran unit test suite `backend/tests/test_model_orchestrator.py`:
- `test_consensus_engine_empty`: PASSED (returns 0 items when no models succeeded)
- `test_consensus_engine_supported_diseases_only`: PASSED (returns exactly 6 evaluated diseases, zero `NOT_EVALUATED` items)
- `test_binary_exclusion_from_disease_consensus`: PASSED (verified denominator $N_d = 1$ when 1 multi-label and 1 binary model run)
- `test_model_orchestrator_execution`: PASSED (verified end-to-end multi-model execution on real radiograph)
- `test_api_orchestrate_endpoint`: PASSED (verified HTTP 200 contract)

### 4.2 Runtime Evidence
On real radiograph `sample data/00022883_008.png`:
- `len(consensus_matrix) == 6`
- `eval_count == 6`
- Narrative text: `Unanimous Negatives: 6/6 evaluated pathologies cleared`
- Excluded categories count: `8`
