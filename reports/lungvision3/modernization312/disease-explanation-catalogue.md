# LungVision AI 3.1.2 — Centralized Disease Explanation Catalogue

**Catalog Version:** `3.1.2-reviewed`  
**Backend Source of Truth:** `backend/app/core/disease_catalog.py`  
**Frontend Mirrored Registry:** `frontend/src/data/diseaseCatalog.ts` (re-exported via `frontend/src/types/explainability.ts`)  
**API Endpoint:** `GET /api/v1/xray/explanations`  

---

## 1. Architecture & Single-Source Governance

All disease-level clinical explanations are maintained centrally in a static, versioned, medically reviewed catalogue (`CATALOG_VERSION = "3.1.2-reviewed"`) rather than generated dynamically or duplicated ad hoc across UI components.

Every supported pathology entry exposes four consistent clinical-communication sections designed for progressive disclosure (`Load More Details ↓`) and printable screening reports:
1. **`what_it_means` (`What it means`)** — Plain-language anatomical and radiographic definition.
2. **`why_it_matters` (`Why it matters`)** — Why clinical review and context matter without diagnostic alarmism.
3. **`ai_screening_interpretation` (`AI screening interpretation`)** — Exact meaning of crossing the model operating threshold (pattern similarity to labeled radiographs, never a confirmed measurement or diagnosis).
4. **`important_limitations` (`Important limitations`)** — Projection/inspiration artifacts, visual overlap with benign or alternative conditions, and non-diagnostic scope.

A safe fallback record (`REVIEW_REQUIRED`) is returned automatically by `get_disease_explanation()` if an unexpected or unlisted disease key is queried.

---

## 2. Covered Conditions (Exact 6 Supported Pathologies)

| Condition | Display Subtitle | Patient Summary Snippet | Key Limitation Highlights |
|---|---|---|---|
| **Cardiomegaly** | Cardiac silhouette enlargement (cardiothoracic ratio > 0.50 on standard PA view) | An enlarged appearance of the heart silhouette on a chest X-ray. | AP portable projection, supine positioning, shallow inspiration, or magnification can artificially widen the heart shadow; cannot replace echocardiography. |
| **Edema** | Fluid accumulation within lung spaces | Fluid congestion or buildup in the lung tissues/air sacs. | Mild congestion, chronic interstitial changes, infection, or under-inspiration can mimic edema; requires clinical volume assessment. |
| **Consolidation** | Pulmonary airspace opacification | An area of lung appearing denser due to fluid, pus, blood, or cellular fill instead of air. | Consolidation visually overlaps with atelectasis, aspiration, hemorrhage, or overlapping soft tissue structures. |
| **Pneumonia** | Radiographic pattern labeled as pneumonia | Focal or patchy airspace opacity associated with infectious lung inflammation labels. | Pneumonia is a clinical-radiographic determination; non-infectious atelectasis, aspiration, or localized edema can look identical; AI cannot identify pathogens. |
| **Atelectasis** | Pulmonary subsegmental or lobar volume loss | Partial collapse or incomplete expansion of part of a lung. | Basilar linear atelectasis is frequent in shallow-inspiration/portable radiographs and overlaps visually with pneumonia or dependent lung markings. |
| **Pneumothorax** | Air within the pleural cavity | Air collecting in the space between the lung surface and chest wall. | Skin folds, scapular borders, tubing/lines, bullae, or low contrast can mimic or obscure small pneumothoraces; urgent clinical correlation governs acute suspicion. |

---

## 3. Exclusion & Scope Guarantees

- The 8 unsupported categories from the canonical 14-label NIH taxonomy (`Infiltration`, `Effusion`, `Nodule`, `Mass`, `Emphysema`, `Fibrosis`, `Pleural_Thickening`, `Hernia`) have zero heads in the 5 verified checkpoints and are excluded from `DISEASE_EXPLANATION_CATALOG` and `/api/v1/xray/explanations` (`supported_diseases` length = 6).
- `ScreeningScope` inside `DetectedFindingsSection` explicitly informs users that unassessed conditions (such as nodules, masses, pleural effusions, or fractures) are outside the supported screening panel and must not be assumed absent.
