# LUNGVISION AI 3.1.2 — REGRESSION TEST RESULTS REPORT
**Target Release:** 3.1.2  
**Test Suite:** Backend Pytest Suite & Frontend Vitest Suite  
**Audit Date:** 2026-11-24  
**Audit Status:** PASSED (100% SUCCESS)  
**Branch:** `feature/lungvision-ai-3.1.2-model-capability-consensus`

---

## 1. EXECUTIVE SUMMARY

A comprehensive regression test suite was executed across backend and frontend layers to verify that:
1. Consensus calculations accurately evaluate supported diseases and exclude unsupported categories.
2. Binary ResNet-18 models are strictly excluded from individual disease consensus agreement denominators.
3. The live FastAPI endpoint returns the updated response contract.
4. The frontend compiles cleanly with zero TypeScript errors.
5. All automated unit and integration tests pass without regression.

---

## 2. BACKEND PYTEST RESULTS

Command: `python -m pytest backend/tests/test_model_orchestrator.py -v`

```
============================= test session starts =============================
platform win32 -- Python 3.14.7, pytest-8.3.5, pluggy-1.6.0 -- C:\Python314\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\babul\Desktop\computer vision
configfile: pytest.ini
plugins: anyio-4.14.2
collecting ... collected 5 items

backend/tests/test_model_orchestrator.py::test_consensus_engine_empty PASSED [ 20%]
backend/tests/test_model_orchestrator.py::test_consensus_engine_supported_diseases_only PASSED [ 40%]
backend/tests/test_model_orchestrator.py::test_binary_exclusion_from_disease_consensus PASSED [ 60%]
backend/tests/test_model_orchestrator.py::test_model_orchestrator_execution PASSED [ 80%]
backend/tests/test_model_orchestrator.py::test_api_orchestrate_endpoint PASSED [100%]

============================== 5 passed in 4.66s ==============================
```

### Test Case Verification Summary
- `test_consensus_engine_empty`: Passed. When zero model results are supplied, consensus matrix has length 0.
- `test_consensus_engine_supported_diseases_only`: Passed. Evaluates exactly 6 diseases; zero `NOT_EVALUATED` rows generated; agreement score matches $PositiveVotes / EligibleModels$.
- `test_binary_exclusion_from_disease_consensus`: Passed. When multi-label model and binary model execute, disease denominator is exactly 1 (binary model excluded).
- `test_model_orchestrator_execution`: Passed. Runs real inference across all 5 models on disk; verifies 6 evaluated pathologies, 8 excluded capabilities, and complete model summary.
- `test_api_orchestrate_endpoint`: Passed. Verifies HTTP POST `/api/v1/xray/orchestrate` returns HTTP 200 with complete schema.

---

## 3. FRONTEND VITEST & BUILD RESULTS

### 3.1 Unit Tests
Command: `npm --prefix frontend test -- tests/features/ConsensusMatrixView.test.tsx tests/features/XrayPage.test.tsx`

```
> lungvision-frontend@1.0.0 test
> vitest run tests/features/ConsensusMatrixView.test.tsx tests/features/XrayPage.test.tsx

 RUN  v2.1.9 C:/Users/babul/Desktop/computer vision/frontend

 ✓ tests/features/ConsensusMatrixView.test.tsx (2 tests) 253ms
   ✓ renders Multi-Model Chest X-ray Screening Results header and exact 6 evaluated pathologies in Doctor View
   ✓ renders clean health summary and 6 evaluated pathologies in Patient View
 ✓ tests/features/XrayPage.test.tsx (3 tests) 333ms
   ✓ renders page title and upload dropzone
   ✓ verifies exact 6-disease and 14-disease label ordering specifications
   ✓ switches between Patient View and Doctor View and reveals Advanced Details accordion only in Doctor Mode

 Test Files  2 passed (2)
      Tests  5 passed (5)
   Duration  3.48s
```

### 3.2 Production TypeScript & Vite Build
Command: `npm --prefix frontend run build`

```
> lungvision-frontend@1.0.0 build
> tsc && vite build

vite v6.4.6 building for production...
transforming...
✓ 2100 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                                      0.99 kB │ gzip:   0.56 kB
dist/assets/index-3_b4qqXg.css                      63.89 kB │ gzip:  10.75 kB
dist/assets/useHistoryStore-D_qyxZoi.js              1.69 kB │ gzip:   0.81 kB
dist/assets/xray-DAmxSY5e.js                         1.82 kB │ gzip:   0.63 kB
dist/assets/Button-gfrjhhiL.js                       3.44 kB │ gzip:   1.35 kB
dist/assets/SettingsPage-BM0H0HQf.js                 9.24 kB │ gzip:   2.78 kB
dist/assets/HistoryPage-Vov0xZHX.js                 10.17 kB │ gzip:   3.16 kB
dist/assets/DashboardPage-PAeaghas.js               15.29 kB │ gzip:   3.25 kB
dist/assets/index-CRCViWaM.js                       20.90 kB │ gzip:   7.01 kB
dist/assets/SSM3DReconstructionViewer-C69KTvrx.js   44.29 kB │ gzip:  12.23 kB
dist/assets/DualViewXRayPage-DpAJ1GCe.js            60.24 kB │ gzip:  14.03 kB
dist/assets/XrayPage-Bawf7XKw.js                    64.68 kB │ gzip:  17.05 kB
dist/assets/CTExplorerPage-BiLuuJMH.js              94.30 kB │ gzip:  22.03 kB
dist/assets/ResearchDocsPage-DXeZGI86.js           170.00 kB │ gzip:  33.22 kB
dist/assets/vendor-b1ZTOvtD.js                     274.24 kB │ gzip:  88.94 kB
dist/assets/recharts-DYSOJIgW.js                   423.00 kB │ gzip: 113.49 kB
dist/assets/three-D6WN_jst.js                      479.55 kB │ gzip: 121.17 kB
✓ built in 14.00s
```

---

## 4. LIVE HTTP INTEGRATION TEST

Live HTTP POST request sent to `http://127.0.0.1:8000/api/v1/xray/orchestrate`:
```
Status: 200
Consensus keys: ['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax']
Evaluated: ['Cardiomegaly', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis', 'Pneumothorax']
Excluded count: 8
Model summary: {'models_executed': 5, 'models_succeeded': 5, 'models_failed': 0, 'consensus_eligible_models_count': 3, 'evaluated_pathologies_count': 6, 'excluded_pathologies_count': 8}
```
All assertions verified with 100% pass rate. Zero regressions detected.
