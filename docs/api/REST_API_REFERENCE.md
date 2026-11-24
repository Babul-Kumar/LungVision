# LUNGVISION AI 3.1 — REST API REFERENCE

**Release:** LungVision AI 3.1.0  
**Base URL:** `http://127.0.0.1:8000/api/v1`  
**Protocol:** HTTP/1.1 REST + WebSockets (Optional) · JSON Responses  
**Documentation:** Interactive Swagger UI at `/docs`, OpenAPI spec at `/openapi.json`  

---

## 1. SYSTEM HEALTH & TELEMETRY

### `GET /api/v1/health`
Retrieves live heartbeat, service status, and timestamp.
- **Response:** `200 OK`
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": "2026-11-24T01:49:44.999852+00:00"
}
```

### `GET /api/v1/health/ready`
Verifies deep learning model weights loaded into memory.
- **Response:** `200 OK`
```json
{
  "status": "ready",
  "models_loaded": {
    "lungvision_phase7_msd121_224_direct": true,
    "lungvision_phase10a_msd121_224_direct": true,
    "densenet121_nih_6disease": true,
    "original_resnet18": true,
    "blur_augmented_resnet18": true
  }
}
```

---

## 2. 2D CHEST RADIOGRAPH ANALYSIS

### `POST /api/v1/xray/orchestrated-inference`
Executes automated 5-model orchestration and computes 14-disease consensus matrix.
- **Content-Type:** `multipart/form-data`
- **Parameters:** `file` (Image file: PNG, JPEG, WebP)
- **Response:** `200 OK`
  - `models`: Dictionary of outputs for all 5 neural networks.
  - `consensus`: 14-disease consensus array with agreement scores, flagged status, and confidence levels.
  - `orchestration_metadata`: Model execution counts, execution time, and system timestamp.

### `POST /api/v1/xray/predict`
Single-model inference with Grad-CAM activation heatmap generation.
- **Parameters:** `file`, `model_id` (optional), `operating_point` (optional).

---

## 3. DUAL-VIEW 3D SSM RECONSTRUCTION

### `POST /api/v1/reconstruction/predict`
Reconstructs 3D bilateral lung surfaces from paired frontal and lateral chest radiographs.
- **Content-Type:** `application/json`
- **Body:**
```json
{
  "frontal_image_base64": "data:image/png;base64,...",
  "lateral_image_base64": "data:image/png;base64,...",
  "n_iterations": 40,
  "include_mesh_geometry": true
}
```
- **Response:** `200 OK`
  - `surface_mesh`: Vertices (Nx3), faces (Mx3), surface normals, and uncertainties.
  - `volumetry`: Total lung volume (mL), left lung (mL), right lung (mL), symmetry ratio.
  - `landmarks`: 3D anatomical landmark coordinates (apices, costophrenic angles, cardiophrenic angles).

---

## 4. 3D CT VOLUMETRIC EXPLORATION

### `POST /api/v1/ct/upload`
Uploads DICOM archive, MetaImage (.mhd/.raw), or NIfTI (.nii/.nii.gz).

### `GET /api/v1/ct/{scan_id}/mesh`
Streams Wavefront OBJ mesh with physical coordinates for Three.js rendering.
- **Query Params:**
  - `structure`: `'lungs'`, `'left_lung'`, `'right_lung'`, `'heart'`, `'airways'`, `'all_organs'`.
  - `step`: Downsampling step (1=full, 2=lightweight).
  - `pad_boundary`: Boolean for watertight closed mesh.

### `GET /api/v1/ct/{scan_id}/slice`
Extracts windowed 2D cross-sectional slice encoded as base64 PNG.
- **Query Params:** `view` ('axial', 'coronal', 'sagittal'), `slice_index`, `window` ('lung', 'mediastinum', 'bone').

---

## 5. DOCUMENTATION & RAG INTELLIGENCE

### `GET /api/v1/documentation`
Returns full catalog of indexed documentation files categorized into 17 domains.

### `GET /api/v1/documentation/document?path={rel_path}`
Retrieves raw Markdown content and word count for a specific document.

### `POST /api/v1/documentation/search`
Vector and keyword search across indexed documentation.
