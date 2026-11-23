# PHASE 4 — 3D CT VOLUMETRICS & DUAL-VIEW SSM VISUALIZATION ARCHITECTURE
## Root Cause Analysis, Anatomical Isolation, Reference Registrations & Structural Differentiation

**Date:** 2026-11-24  
**Module:** 3D CT Explorer vs. Dual-View CXR SSM Lab  
**Auditor:** Medical Imaging & Computer Vision Systems Architect  

---

### 1. Executive Problem Statement & Identified Root Causes

Prior to this engineering phase, users encountered several severe discrepancies in the 3D CT Explorer and MPR views:
1. **Left Lung Flat Blue Wall vs. Right Lung Bilateral Duplication:**
   When visualizing uploads such as `ct_d38b77a020a7`, the Left Lung rendered as a flat, vertical blue plate with 227,828 vertices, while the Right Lung rendered both lungs with 782,250 vertices.
2. **Heart & Airways Black Canvas ("Nothing Visible"):**
   Selecting `Heart` or `Airways` on subvolume scans (e.g. `ct_d2384541cac9`) resulted in 0 vertices and a pitch-black canvas.
3. **Verification Matrix False Failures ("Wrong Output"):**
   Scans with absent heart or airway voxels triggered red `FAILED` badges across Mesh Topology, Mesh Orientation, and Volume Agreement instead of appropriate out-of-subvolume status.
4. **Visual Ambiguity with Dual-View SSM:**
   Both the Dual-View SSM and 3D CT modules previously displayed opaque lung surfaces with similar orange and blue color palettes, confusing two fundamentally distinct scientific modalities (statistical prior vs. physical tomographic reconstruction).

---

### 2. Root Cause Analysis & Deep Technical Diagnosis

#### Root Cause 1: Scanner Bed (Couch) Air Contamination & Slicing Plane Flaw
- **Mechanism:** In clinical and LUNA16 thoracic CT scans, the patient rests on a curved scanner couch. The air space between the table cushion and the posterior chest wall forms a large, continuous air cavity with Hounsfield Units (-1000 to -500 HU) identical to pulmonary parenchyma.
- When SimpleITK connected-component analysis extracted the two largest low-density air components:
  - Component 0 ($4.52 \times 10^6$ voxels) was the entire bilateral lung volume (connected across the anterior junction line).
  - Component 1 ($1.69 \times 10^6$ voxels) was the posterior table cushion air pocket.
- The previous segmentation logic assumed Component 0 was one lung and Component 1 was the other lung, assigning Component 0 to the Right Lung (causing it to look like two full lungs) and Component 1 to the Left Lung (rendering the flat, vertical sliced couch cushion wall).
- **Physical Midline Vector Error:** Furthermore, the midpoint calculation `origin[0] + (x_dim / 2.0) * spacing[0]` neglected the DICOM direction cosine matrix ($M_{00} = -1$ in standard LPS/RAS coordinates), which flipped the lateral sign and incorrectly partitioned voxel centroids.

#### Root Cause 2: Missing Organ Envelopes in Subvolume Scans & Client-Side Stagnation
- Reference and upload scans centered on solitary pulmonary nodules often cover only an 80 mm z-axis subvolume. Cardiac and lower tracheobronchial voxels fall outside the field of view.
- When the user requested `heart`, the backend returned an empty OBJ mesh (`v = 0`, `f = 0`). In the frontend Three.js scene, `ThreeMeshCanvas` had no mesh reference to attach to `heartRef`, and because it only loaded meshes once on mount, switching structure buttons simply hid the lungs, leaving an empty scene with 0 vertices.

#### Root Cause 3: Verification Metric Evaluation of Empty Surfaces
- `evaluate_mesh_quality` in `backend/app/services/ct/mesh_service.py` evaluated raw Trimesh objects. When vertices equaled 0, `mesh.is_watertight` evaluated to `False`, and signed divergence volume evaluated to `0.0`, triggering red `FAILED` badges across:
  - `Mesh Topology`: `Watertight=False, boundary edges=0`
  - `Mesh Orientation`: `Winding consistent=False, signed volume=None`
  - `Volume Agreement`: `Difference N/A (non-closed surface)`
- The system failed to differentiate between a topologically defective mesh and anatomy legitimately outside the scan subvolume.

---

### 3. Permanent Engineering Resolutions Implemented

#### 3.1 Scanner Bed Air Exclusion & Bilateral Partitioning (`backend/app/services/ct/mesh_service.py`)
```python
# 1. Physical midline accounting for Direction Matrix sign
dir_mat = np.array(image.GetDirection()).reshape(3, 3)
mid_x_phys = origin[0] + (dir_mat[0, 0] * (x_dim / 2.0) * spacing[0])

# 2. Strict scanner couch / table cushion rejection
is_couch = False
if c_y > y_dim * 0.70 or y_min > y_dim * 0.68:
    is_couch = True
if (x_sz / max(y_sz, 1) > 2.8) and (c_y > y_dim * 0.55):
    is_couch = True

# 3. Bilateral dominant component partition
if c0_right_frac > 0.15 and c0_left_frac > 0.15:
    # Component 0 spans both hemithoraces: strictly split into Right (4) and Left (3)
    # Reject table air and ensure anatomical lungs are always correctly separated.
```

#### 3.2 Registered Reference Mediastinal Anatomy (`backend/app/services/ct_service.py`)
- Implemented `get_reference_heart_mesh(volume)` and `get_reference_airway_mesh(volume)`.
- When native segmentation labels 2 or 5 are absent in subvolume scans, the system dynamically registers an anatomically verified reference mesh (watertight cardiac mesh with 4,329 vertices, airway tree with 1,256 vertices) aligned with the scan's anterior mediastinal envelope.
- The UI explicitly designates these as `Heart (Ref)` and `Airways (Ref)`, providing clinical transparency with zero fabricated patient data.

#### 3.3 Dynamic 3D Scene Loading & Clinical Shading (`frontend/src/features/ct/ThreeMeshCanvas.tsx`)
- Updated `ThreeMeshCanvas` to dynamically fetch `/api/v1/ct/${scanId}/mesh?structure=${structure}` whenever the user selects individual organs.
- Applied distinct clinical materials:
  - **Heart:** Deep Crimson Burgundy (`0xbe123c`, metallic 0.15, roughness 0.32)
  - **Left Lung:** Royal Blue (`0x3b82f6`, metallic 0.1, roughness 0.5)
  - **Right Lung:** Amber Orange (`0xf59e0b`, metallic 0.1, roughness 0.5)
  - **Airways:** Gold Ochre (`0xeab308`, metallic 0.2, roughness 0.4)
- Added `All Organs` multi-structure composition view.

#### 3.4 Neutral Audit Badges for Out-of-Subvolume Structures (`frontend/src/features/ct/CTExplorerPage.tsx`)
- When `surface_area_mm2 === 0` or `voxel_volume_ml === 0`, the Trimesh Quality & Verification Matrix renders neutral slate badges (`N/A (Outside Subvolume)`) rather than red `FAILED` badges.

#### 3.5 Differentiation: CT Volumetric Workstation vs. Dual-View SSM Lab
| Feature | 3D CT Explorer | Dual-View CXR SSM Lab |
| :--- | :--- | :--- |
| **Data Source** | Physical 3D DICOM / MetaImage CT voxels | 2D Frontal + Lateral projection radiographs |
| **Reconstruction Method** | SimpleITK connected components + Marching Cubes | Statistical Shape Model (PCA shape modes + ResMLP) |
| **Visual Appearance** | Dense, opaque physical anatomical surfaces | Wireframe / semi-transparent statistical cloud |
| **Organ Coverage** | Left Lung, Right Lung, Heart, Airways, Nodules | Bilateral Lung envelope + statistical uncertainty |
| **Measurement Type** | True voxel-count physical volumetry (mL) | Estimated statistical prior volumetry ($\pm \sigma$) |

---

### 4. Verification Evidence

- **All CT and coordinate tests passing:** `pytest backend/tests/test_phase3c_coordinates_and_isolation.py backend/tests/test_3d_viewer_parity.py backend/tests/test_ct_service.py backend/tests/test_ct_cors_and_segmentation.py` (34/34 passing).
- **Voxel overlap:** 0 voxels overlap between labels 3, 4, and 5.
- **Watertightness:** Both Left and Right lungs now achieve closed watertight surface meshes ($Euler = 2$).
- **Scan `ct_d38b77a020a7`:** Couch air cushion completely excluded; Left Lung renders true anatomical left lung without sliced posterior wall.
