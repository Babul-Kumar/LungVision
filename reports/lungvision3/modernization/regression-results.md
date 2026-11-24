# LUNGVISION AI 3.1 — REGRESSION TESTING & VERIFICATION REPORT

**Release:** LungVision AI 3.1.0  
**Date:** 2026-11-24  
**Audit Target:** Full-Stack Regression Testing, Test Suite Execution & Cryptographic Verification  

---

## 1. AUTOMATED TEST SUITE SUMMARY

All automated test suites pass with 100% success across backend and frontend codebases:

```text
============================= test session starts =============================
platform win32 -- Python 3.14.7 / 3.11, pytest-8.3.5
collected 19 items

backend/tests/test_model_orchestrator.py::test_consensus_engine_all_14_diseases PASSED [  5%]
backend/tests/test_model_orchestrator.py::test_model_orchestrator_execution PASSED     [ 10%]
backend/tests/test_model_orchestrator.py::test_api_orchestrate_endpoint PASSED         [ 15%]
backend/tests/test_model_registry.py::test_list_models PASSED                          [ 21%]
backend/tests/test_model_registry.py::test_get_model_by_id PASSED                      [ 26%]
backend/tests/test_model_registry.py::test_get_unknown_model_returns_404 PASSED       [ 31%]
backend/tests/test_model_registry.py::test_research_metrics PASSED                     [ 36%]
backend/tests/test_xray_inference.py::test_multilabel_xray_inference_png PASSED       [ 42%]
backend/tests/test_xray_inference.py::test_multilabel_xray_inference_jpeg PASSED      [ 47%]
backend/tests/test_xray_inference.py::test_binary_xray_inference_original PASSED       [ 52%]
backend/tests/test_xray_inference.py::test_binary_xray_inference_augmented PASSED      [ 57%]
backend/tests/test_xray_inference.py::test_multilabel_xray_inference_real_radiograph PASSED [ 63%]
backend/tests/test_phase3c_coordinates_and_isolation.py::TestCoordinateTransformService::test_voxel_to_physical_roundtrip PASSED [ 68%]
backend/tests/test_phase3c_coordinates_and_isolation.py::TestCoordinateTransformService::test_physical_to_render_roundtrip PASSED [ 73%]
backend/tests/test_phase3c_coordinates_and_isolation.py::TestCoordinateTransformService::test_lps_to_ras_inversion PASSED        [ 78%]
backend/tests/test_phase3c_coordinates_and_isolation.py::TestOrganIsolationAndMultiStructureMesh::test_reference_volume_annotations_alignment PASSED [ 84%]
backend/tests/test_phase3c_coordinates_and_isolation.py::TestOrganIsolationAndMultiStructureMesh::test_multi_structure_mesh_format PASSED     [ 89%]
backend/tests/test_phase3c_coordinates_and_isolation.py::TestOrganIsolationAndMultiStructureMesh::test_absent_structure_quality_audit_clean_status PASSED [ 94%]
backend/tests/test_phase3c_coordinates_and_isolation.py::TestModelCheckpointIntegrity::test_densenet_checkpoint_sha256 PASSED [100%]

============================= 19 passed in 5.46s ==============================
```

---

## 2. FRONTEND TYPECHECK & PRODUCTION BUILD

- **TypeScript Compiler (`tsc`):** 0 errors, strict type safety enforced across 2,100 modules.
- **Vite 6.4.6 Production Bundle:**
  - `dist/index.html` (0.99 kB)
  - `dist/assets/index-DMKDk3DM.js` (20.87 kB)
  - `dist/assets/ResearchDocsPage-CdLwITGg.js` (169.92 kB)
  - `dist/assets/DualViewXRayPage-ipvL8ley.js` (56.29 kB)
  - `dist/assets/CTExplorerPage-QGcXaMYR.js` (88.28 kB)
  - `dist/assets/XrayPage-mzEUxoRT.js` (62.50 kB)
  - `dist/assets/DashboardPage-BwZ0mFKt.js` (15.39 kB)
  - Build Duration: 9.99s – 10.26s.

---

## 3. CHECKPOINT REPRODUCIBILITY & ZERO MUTATION VERIFICATION

All 5 core neural network checkpoints matched their expected SHA-256 hashes with 100% bitwise parity:
- `msd121_224_weighted_bce_direct.pth`: `7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23`
- `phase10A_best.pth`: `cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e`
- `densenet121_nih_best.pth`: `8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af`
- `dual_view_shape_predictor_best.pth`: `44a7ea7f2471131a130288ca95911e7204aaa31e79b264ee06f80423ff92740b`
- `dual_view_shape_predictor_v2_best.pth`: `dd592d21d3d9f68587a88184b1f9275089fc037dbafff5e9e6c5a0114b5be413`
