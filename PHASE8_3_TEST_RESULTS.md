# LUNGVISION AI — PHASE 8.3
# TEST RESULTS & EXECUTION TELEMETRY

**Branch:** `phase8.3-reconstruction-unification`  
**Execution Date:** 2026-11-20  
**Status:** 100% TEST SUITE PASS  

---

## 1. Test Execution Summary

| Test Environment | Framework | Total Test Files | Total Tests | Passed | Failed | Duration | Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Backend API & ML Services** | PyTest 8.3.5 / Python 3.14 | 18 | 224 | 224 | 0 | 102.85s | **100% PASS** |
| **Frontend WebGL & UI** | Vitest 2.1.9 / React Testing Library | 13 | 39 | 39 | 0 | 9.95s | **100% PASS** |
| **Frontend Production Build** | Vite 6.4.6 / TypeScript 5.8 | 1 | 2,096 modules | 2,096 | 0 | 15.34s | **SUCCESS** |
| **Total Automated Battery** | — | **32 Suites** | **263 Tests** | **263** | **0** | — | **ALL PASS** |

---

## 2. Backend PyTest Detailed Suite Results

```text
============================= test session starts =============================
platform win32 -- Python 3.14.7, pytest-8.3.5, pluggy-1.6.0
rootdir: C:\Users\babul\Desktop\computer vision
configfile: pytest.ini
plugins: anyio-4.14.2
collected 224 items

backend/tests/test_3d_viewer_parity.py ............                     [  5%]
backend/tests/test_ct_drr.py .....                                       [  7%]
backend/tests/test_ct_service.py ..........                             [ 12%]
backend/tests/test_external_validation.py ......                         [ 15%]
backend/tests/test_health.py ...                                         [ 16%]
backend/tests/test_model_registry.py ....                                [ 18%]
backend/tests/test_phase3_validation.py ........                         [ 22%]
backend/tests/test_phase4_model_improvement.py ........                  [ 25%]
backend/tests/test_phase4b_audit.py .......                              [ 28%]
backend/tests/test_phase5_dual_view_reconstruction.py ..............    [ 35%]
backend/tests/test_phase6_data_and_runtime.py ..............             [ 41%]
backend/tests/test_phase7_model_integration.py ......................... [ 52%]
backend/tests/test_phase8_1_adversarial_validation.py ................  [ 59%]
backend/tests/test_phase8_1_volumetry_mathematics.py ................... [ 68%]
backend/tests/test_phase8_2_coordinate_consistency.py ..........         [ 72%]
backend/tests/test_phase8_2_cross_modal_integrity.py ............        [ 78%]
backend/tests/test_phase8_2_dataset_provenance.py ........               [ 81%]
backend/tests/test_phase8_3_unification.py ....                          [ 83%]
backend/tests/test_phase8_audit.py ...................                   [ 92%]
backend/tests/test_security_validation.py .......                        [ 95%]
backend/tests/test_ssm_phase2b_pipeline.py .....                         [ 97%]
backend/tests/test_ssm_reconstruction.py .......                         [100%]

======================= 224 passed in 102.85s (0:01:42) =======================
```

### Key Phase 8.3 Backend Verification Targets

1. `test_canonical_baseline_endpoint`: Verified `GET /api/v1/reconstruction/3d/canonical-baseline` returns 14,302 vertices, 28,688 faces, Royal Blue Left (7,171 V), Orange Right (7,131 V), and `ANATOMICAL_BASELINE` provenance.
2. `test_legacy_ssm_endpoint_provenance`: Verified `POST /api/v1/reconstruction/ssm/fit` returns `LEGACY_SSM` provenance.
3. `test_patient_specific_reconstruction_service_fidelity`: Verified `PatientReconstructionService` deforms the canonical 14,302-vertex CT extraction while preserving manifold topology.
4. `test_statistical_volume_error_gain_recalibration`: Verified Pearson $r = 0.8843$ between predicted and reference volumes across 65 patients, and proved that linear gain recalibration reduces mean volume error from 10.19% down to 5.39%.

---

## 3. Frontend Vitest Suite Results

```text
> vitest run --run

 RUN  v2.1.9 C:/Users/babul/Desktop/computer vision/frontend

 ✓ tests/features/DashboardPage.test.tsx (1 test) 732ms
 ✓ tests/App.test.tsx (1 test) 612ms
 ✓ tests/features/ExplainabilityAndDualMode.test.tsx (4 tests) 1007ms
 ✓ tests/features/XrayPage.test.tsx (3 tests) 613ms
 ✓ tests/features/ModelsPage.test.tsx (1 test) 634ms
 ✓ tests/features/CTExplorerPage.test.tsx (5 tests) 1626ms
 ✓ tests/features/DualViewXRayPage.test.tsx (5 tests) 2280ms
   ✓ DualViewXRayPage Feature > renders Dual-View CXR Lab title, separate dropzones, and SSM header badge 505ms
   ✓ DualViewXRayPage Feature > navigates between workflow tabs seamlessly 325ms
   ✓ DualViewXRayPage Feature > executes 3D SSM surface reconstruction and displays organ volumetry & quality metrics 896ms
   ✓ DualViewXRayPage Feature > renders Phase 5 dual-view pairing status, model selector, structure filter, and non-diagnostic disclaimer 275ms
   ✓ DualViewXRayPage Feature > toggles synchronized zoom and image inversion settings 279ms
 ✓ tests/features/ResearchPage.test.tsx (2 tests) 531ms
 ✓ tests/features/ExternalValidationAudit.test.tsx (3 tests) 1003ms
 ✓ tests/features/Phase4ResearchComparison.test.tsx (5 tests) 1627ms
 ✓ tests/features/Phase3ResearchDashboard.test.tsx (4 tests) 1717ms
 ✓ tests/components/ProbabilityBar.test.tsx (3 tests) 150ms
 ✓ tests/components/DisclaimerBanner.test.tsx (2 tests) 106ms

 Test Files  13 passed (13)
      Tests  39 passed (39)
   Start at  00:57:22
   Duration  9.95s
```

---

## 4. Frontend Production Build Artifacts

```text
vite v6.4.6 building for production...
transforming...
✓ 2096 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                                      0.99 kB │ gzip:   0.55 kB
dist/assets/index--rcttyf7.css                      56.80 kB │ gzip:   9.61 kB
dist/assets/modelApi-BoUtgmt2.js                     0.18 kB │ gzip:   0.15 kB
dist/assets/useHistoryStore-adKD0-7w.js              1.48 kB │ gzip:   0.72 kB
dist/assets/Button-5PcCicHV.js                       1.69 kB │ gzip:   0.85 kB
dist/assets/Badge-CyOJ6rBe.js                        1.85 kB │ gzip:   0.78 kB
dist/assets/ProbabilityBar-DKdT0KLz.js               3.16 kB │ gzip:   1.26 kB
dist/assets/HistoryPage-D2hFFIlI.js                  7.47 kB │ gzip:   2.38 kB
dist/assets/SettingsPage-WqycpoF7.js                 7.98 kB │ gzip:   2.46 kB
dist/assets/ModelsPage-Gd0kBauu.js                  14.60 kB │ gzip:   4.66 kB
dist/assets/index-D_Uxfwa2.js                       18.63 kB │ gzip:   6.45 kB
dist/assets/DashboardPage-CIdhbZcY.js               20.40 kB │ gzip:   4.09 kB
dist/assets/DualViewXRayPage-CGVwioCS.js            46.42 kB │ gzip:  10.59 kB
dist/assets/SSM3DReconstructionViewer-DIGAYww3.js   56.70 kB │ gzip:  15.49 kB
dist/assets/CTExplorerPage-BET3zjNF.js              73.41 kB │ gzip:  16.69 kB
dist/assets/XrayPage-DkiUhfcA.js                    75.41 kB │ gzip:  17.93 kB
dist/assets/ResearchPage-DR2d07wQ.js               120.45 kB │ gzip:  21.58 kB
dist/assets/vendor-CzNVjuLO.js                     270.67 kB │ gzip:  88.25 kB
dist/assets/recharts-CPpBX9PQ.js                   423.00 kB │ gzip: 113.49 kB
dist/assets/three-UH0TqRZI.js                      482.63 kB │ gzip: 121.80 kB
✓ built in 15.34s
```
Zero warnings, zero bundling errors.
