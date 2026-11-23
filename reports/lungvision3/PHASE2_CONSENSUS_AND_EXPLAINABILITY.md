# PHASE 2 — MULTI-MODEL DISEASE CONSENSUS & 14-PATHOLOGY MATRIX
## Mathematical Consensus Agreement, Split Decision Isolation & Dual Presentation

**Date:** 2026-11-24  
**Module:** Consensus Engine & Clinical Explainability  
**Status:** Implemented & Verified  

---

### 1. Consensus Methodology & Mathematical Formulation

To eliminate subjective interpretation and prevent the dangerous clinical practice of averaging probability outputs across non-identical model architectures, LungVision AI 3.0 implements the **ConsensusEngine** (`backend/app/services/consensus_engine.py`).

For any thoracic pathology $d \in \mathcal{D}_{14}$ and set of active screening models $\mathcal{M}$:

$$\text{Eligible Models}(\mathcal{M}, d) = \{ m \in \mathcal{M} \mid d \in \text{Labels}(m) \land \text{Status}(m) = \text{SUCCESS} \}$$

$$\text{Positive Votes}(\mathcal{M}, d) = \{ m \in \text{Eligible Models} \mid p_m(d) \ge \tau_m(d) \}$$

$$\text{Agreement Score}(d) = \frac{|\text{Positive Votes}(\mathcal{M}, d)|}{|\text{Eligible Models}(\mathcal{M}, d)|}$$

---

### 2. Clinical Classification Taxonomy

Based on the agreement score and individual model activation margins, each pathology is categorized into one of five unambiguous consensus states:

1. **PRIMARY CONSENSUS ($\text{Agreement} \ge 0.66$):**
   Supermajority or unanimous agreement across models that the pathology is present above operational decision boundaries. Triggers high-priority clinical review alerts.
2. **ADDITIONAL FINDINGS ($\text{Agreement} < 0.66$ with isolated high confidence):**
   An individual model flags the pathology with high activation ($p \ge 0.60$), while other models do not meet their respective thresholds.
3. **DISAGREEMENT ($0 < \text{Agreement} < 0.66$):**
   Split decisions between models (e.g. 1 positive vote, 2 negative votes). Highlights cases of diagnostic ambiguity.
4. **CONCURRENCE NEGATIVE ($\text{Agreement} = 0.0$):**
   Unanimous agreement across all eligible models that no radiographic evidence of the pathology exists.
5. **NOT EVALUATED ($|\text{Eligible Models}| = 0$):**
   Transparently designates pathologies outside the active models' head outputs (e.g. rare conditions requiring secondary specialized models), ensuring zero fabricated predictions.

---

### 3. Complete 14-Pathology Thoracic Panel

The consensus matrix maps all 14 canonical categories from the NIH ChestX-ray14 taxonomy:
1. `Cardiomegaly` (Cardiovascular Silhouette)
2. `Edema` (Pulmonary Interstitial / Alveolar Fluid)
3. `Consolidation` (Airspace Opacification)
4. `Pneumonia` (Infectious Consolidation)
5. `Atelectasis` (Volume Loss / Segmental Collapse)
6. `Pneumothorax` (Pleural Air Accumulation)
7. `Infiltration` (Parenchymal Opacity)
8. `Effusion` (Pleural Fluid Blunting)
9. `Nodule` (Focal Parenchymal Lesion $\le 30$ mm)
10. `Mass` (Pulmonary/Mediastinal Lesion $> 30$ mm)
11. `Emphysema` (Alveolar Airspace Enlargement)
12. `Fibrosis` (Reticular Scarring)
13. `Pleural Thickening` (Membrane Fibrosis)
14. `Hernia` (Diaphragmatic Defect)

---

### 4. Dual Presentation Synthesizer

The ConsensusEngine automatically generates two separate interpretive summaries:
- **Patient-Friendly Plain English:** Written in clear, non-jargon language explaining agreed findings, clarifying uncertainty, and emphasizing partnership with their personal doctor.
- **Doctor / Researcher Technical Telemetry:** High-density clinical overview detailing evaluated architectures, binary ResNet-18 agreement ratios, exact operating points, decision margins, and estimated normal study probability.
