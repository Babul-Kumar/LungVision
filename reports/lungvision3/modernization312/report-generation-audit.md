# LungVision AI 3.1.2 — Printable & PDF Report Generation Audit

**Component:** `frontend/src/features/xray/components/PrintableScreeningReport.tsx`  
**Print Stylesheet & Shell Integration:** `frontend/src/index.css` (`@media print`), `AppLayout.tsx`, `Navbar.tsx`, `Sidebar.tsx` (`print:hidden`)  
**Trigger Paths:** `Report Preview` modal (with `Print / Save as PDF`) and direct `Print Report` action on `ScreeningResultHeader`

---

## 1. Baseline Defect Resolved

In pre-3.1.2 builds, clicking `Print Report` invoked bare `window.print()` with no `@media print` styling and no structured clinical report layout. As a result, navigation bars, sidebars, raw button chrome, dark backgrounds, and partially collapsed JSON/table widgets printed across clipped pages.

---

## 2. Print Architecture & DOM Isolation

- **`PrintableScreeningReport.tsx`:**
  - Uses `window` `beforeprint` / `afterprint` listeners alongside `ReactDOM.flushSync()` on direct Print clicks so the printable sheet (`printable-report-sheet` / `hidden print:block`) is **only** mounted in active DOM during printing or when `Report Preview` modal is open.
  - Guarantee: Hidden print DOM never duplicates visible screen headings, text, or ARIA landmarks during normal interactive browsing or Vitest/screen-reader evaluation (`ConsensusMatrixView.test.tsx` explicitly verifies no duplicated screen text).
- **Navigation Suppression (`print:hidden` + `@media print`):**
  - `AppLayout.tsx`, `Navbar.tsx`, and `Sidebar.tsx` carry `print:hidden`.
  - `frontend/src/index.css` sets `@page { size: A4; margin: 14mm; }`, hides `[data-print-hide="true"]` and `.print\\:hidden` unconditionally in `@media print`, enforces crisp white background and dark slate text, and applies `break-inside: avoid` on clinical report cards.

---

## 3. Report Content & Data Alignment

Verified directly in live preview (`reports/lungvision3/modernization312/screenshots/12_printable_report.png`):
1. **Header & Metadata:** `LUNGVISION AI • THORACIC SCREENING REPORT`, `Chest X-ray AI Screening Summary`, Study ID, UTC timestamp, **Section 1: Examination Information** (Source File, Modality, Report Mode `Patient-Friendly Summary` vs `Clinician / Technical Report`, Evaluated Panel `6 Supported Pathologies`).
2. **Overall Screening Result (Section 2):** Mirrors exact `screening_status` headline (`Abnormal pattern detected`, `No high-confidence abnormal pattern detected`, or `Screening result inconclusive`), supporting text, and clinician decision basis.
3. **Detected Screening Findings (Section 3):** Lists only positively flagged findings from `evaluated_findings` with model agreement ratio (`2 of 3 eligible models`, etc.), or exact binary-only / negative / inconclusive notice. Zero `Estimated Normal Probability` and zero unsupported disease placeholders.
4. **Concise Explanations (Section 4):** Pulls verbatim `What it means`, `Why it matters`, and `AI screening interpretation` for flagged findings from the centralized catalogue (`diseaseCatalog.ts`).
5. **Clinician / Technical Appendix (Doctor Mode only):** Appends model-level per-disease probabilities, thresholds, binary screener flags, consensus counts, Grad-CAM explainability thumbnails, and clinical non-diagnostic disclaimer (`outputs support clinical review and do not replace evaluation by a licensed physician or radiologist`).
6. **Zero Legacy Terms:** No `"66.7% Estimated Normal Probability"` and no `"14-pathology"` or `"Requires extended 14-disease classifier"` strings appear anywhere in the report.
