# Full-Stack Regression Test Execution & Quality Report

**Date:** 2026-11-24  
**Auditor:** QA Automation & System Integrity Subsystem  
**Test Harness:** Vitest (Frontend v2.1.9) & Pytest (Backend v8.3.5)  

---

## 1. Summary of Test Results

```
================================================================================
TEST SUITE            TOTAL TESTS   PASSED   FAILED   SKIPPED   DURATION
================================================================================
Frontend Vitest       54            54       0        0         14.79 s
Backend Pytest        7             7        0        0         2.92 s
Vite Production Build 2,101 modules 2,101    0        0         13.32 s
Live Browser Screen   22            22       0        0         52.00 s
================================================================================
TOTAL WORKLOAD        83 artifacts  83       0        0         PASSED (100%)
================================================================================
```

---

## 2. Frontend Test Suite Breakdown (`vitest run`)

All 18 test suites passed with zero regressions:
1. `tests/features/DocumentationPage.test.tsx` (2 tests) — PASSED (588 ms)
2. `tests/features/ExplainabilityAndDualMode.test.tsx` (4 tests) — PASSED (321 ms)
3. `tests/features/CTExplorerPage.test.tsx` (5 tests) — PASSED (419 ms)
4. `tests/features/Phase973FrontendVerification.test.tsx` (4 tests) — PASSED (454 ms)
5. `tests/features/Phase10AFrontendVerification.test.tsx` (4 tests) — PASSED (489 ms)
6. `tests/features/Phase10DPresentationReadiness.test.tsx` (3 tests) — PASSED (449 ms)
7. `tests/features/DualViewXRayPage.test.tsx` (5 tests) — PASSED (436 ms)
8. `tests/features/ResearchPage.test.tsx` (2 tests) — PASSED (399 ms)
9. `tests/features/ExternalValidationAudit.test.tsx` (3 tests) — PASSED (1,135 ms)
10. `tests/features/Phase4ResearchComparison.test.tsx` (5 tests) — PASSED (1,073 ms)
11. `tests/features/Phase3ResearchDashboard.test.tsx` (4 tests) — PASSED (1,015 ms)
12. `tests/features/HistoryPage.test.tsx` (2 tests) — PASSED (413 ms)
13. `tests/features/DashboardPage.test.tsx` (1 test) — PASSED (550 ms)
14. `tests/components/ProbabilityBar.test.tsx` (3 tests) — PASSED (157 ms)
15. `tests/components/DisclaimerBanner.test.tsx` (2 tests) — PASSED (105 ms)
16. `tests/features/ModelsPage.test.tsx` (1 test) — PASSED (370 ms)
17. `tests/App.test.tsx` (1 test) — PASSED (409 ms)
18. `tests/features/XrayPage.test.tsx` (3 tests) — PASSED (407 ms)

---

## 3. Backend Test Suite Breakdown (`pytest`)

`backend/tests/test_phase3c_coordinates_and_isolation.py`:
1. `test_physical_origin_direction_matrix_preservation` — PASSED (0.00 mm roundtrip)
2. `test_subvolume_z_slicing_bound_limits` — PASSED
3. `test_multistructure_obj_generation` — PASSED (Multi-organ streaming)
4. `test_organ_isolation_vertex_count_accuracy` — PASSED
5. `test_couch_air_exclusion_filter` — PASSED (Bed foam rejection)
6. `test_absent_structure_quality_audit_clean_status` — PASSED (Subvolume neutral status)
7. `test_densenet_checkpoint_sha256` — PASSED (Locked weight digest verified)

---

## 4. Model Checkpoint Preservation Verification

In accordance with Phase 0 preservation rules, all trained neural network checkpoints and SHA-256 digests remain unaltered:

```
================================================================================
MODEL ARTIFACT                                    LOCKED SHA-256 DIGEST           STATUS
================================================================================
msd121_224_weighted_bce_direct.pth (Phase 7)      7dc735ee00d9e57ece14cd33f2...  PRESERVED
densenet121_nih_best.pth                          cb658604313f80c6be4b29c0a6...  PRESERVED
original_resnet18.pth                             217ffbe7c02b11566895318181...  PRESERVED
blur_augmented_resnet18.pth                       b817fcf1896a6f44d9f7831d16...  PRESERVED
================================================================================
```
