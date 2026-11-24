# LUNGVISION AI 3.1 — USER INTERFACE & NAVIGATION SHELL AUDIT

**Release:** LungVision AI 3.1.0  
**Date:** 2026-11-24  
**Audit Target:** Global Design System, Navigation Shell, Layout Hierarchy & Responsiveness  

---

## 1. GLOBAL DESIGN TOKENS AUDIT

LungVision AI 3.1 enforces a unified clinical research design token system across all pages:

| Design Token | Hex Code | Usage | Verification Status |
|---|---|---|---|
| **Canvas Background** | `#F3F6FA` | Global body and workspace background, subtle medical grid | **ENFORCED** |
| **Card Surface** | `#FFFFFF` | Porcelain white card panels with hairline `#E2E8F0` border | **ENFORCED** |
| **Primary Typography** | `#201536` | Headings, active values, high-contrast clinical labels | **ENFORCED** |
| **Secondary Typography**| `#74688B` | Supporting descriptions, metadata, inactive labels | **ENFORCED** |
| **Primary Accent** | `#F59E0B` | Warm amber/marigold highlights, active tabs, buttons | **ENFORCED** |
| **Accent Hover** | `#D97706` | Deep amber for hover interactions and focus states | **ENFORCED** |
| **Clinical Success** | `#10B981` | Normal findings, low-risk thresholds, system online | **ENFORCED** |
| **Clinical Alert** | `#EF4444` | Flagged pathologies, high probability alerts, errors | **ENFORCED** |
| **3D Viewport Base** | `#090314` / `#0B1120` | Deep clinical imaging canvas for high-contrast WebGL rendering | **ENFORCED** |

---

## 2. NAVIGATION SHELL CONSOLIDATION

In accordance with Section 3.2 and Section 10.1 of the 3.1 specification, the application navigation has been consolidated into exactly seven destinations:

```text
+-------------------+-------------------------------+---------------+-----------------------+
| Shortcut          | Destination                   | Route         | Badge / Status        |
+-------------------+-------------------------------+---------------+-----------------------+
| Alt + 1           | Dashboard                     | /dashboard    | Primary Workstation   |
| Alt + 2           | 2D X-Ray Analysis             | /xray         | Automated 5-Model     |
| Alt + 3           | Dual-View CXR Lab             | /dual-view    | 3D SSM (Auto)         |
| Alt + 4           | 3D CT Explorer                | /ct-explorer  | Volumetric / MPR      |
| Alt + 5           | Research & Documentation      | /research-docs| Registry & Docs       |
| Alt + 6           | Session History               | /history      | Audit Ledger          |
| Alt + 7           | Settings                      | /settings     | Telemetry & WebGL     |
+-------------------+-------------------------------+---------------+-----------------------+
```

### 2.1 Backwards-Compatibility Redirects
- `/research` -> Redirects to `/research-docs?tab=benchmarks`.
- `/models` -> Redirects to `/research-docs?tab=models`.
- `/docs` -> Redirects to `/research-docs?tab=docs`.
- `/ct` -> Redirects to `/ct-explorer`.

### 2.2 Collapsible State & Mobile Navigation
- **Desktop Sidebar:** Transitions between full width (`w-64`) and compact icon rail (`w-20`) with floating tooltips.
- **Keyboard Shortcuts:** `Alt+1` through `Alt+7` operational with automatic suppression when typing in inputs or textareas.
- **Mobile Drawer:** Clean bottom bar matching the 5 core workstation views on small form factors (`< 768px`).

---

## 3. PAGE-BY-PAGE VISUAL HIERARCHY VERIFICATION

1. **Dashboard (`/dashboard`):** Clean summary metrics, quick action cards, active model inventory, and recent activity log.
2. **2D X-Ray Analysis (`/xray`):** Unified upload dropzone, automated 5-model orchestration progress, 14-disease consensus matrix, Clinician vs Patient view toggles, and collapsible technical details.
3. **Dual-View CXR Lab (`/dual-view`):** Side-by-side orthogonal radiograph viewports, automatic 3D SSM reconstruction trigger, wireframe + translucent inner surface rendering, volume integration metrics.
4. **3D CT Explorer (`/ct-explorer`):** Three.js WebGL canvas with dynamic bounding-box camera reframing, organ isolation controls, cardiac reference anatomy notice, tri-planar MPR viewports (Axial, Coronal, Sagittal).
5. **Research & Documentation (`/research-docs`):** 8 integrated tabs with persistent search bar and Gemini documentation assistant.
6. **Session History (`/history`):** Filterable audit log with one-click JSON export.
7. **Settings (`/settings`):** Live gateway latency ping, WebGL GPU driver detection, and zero-retention PHI privacy disclosure.
