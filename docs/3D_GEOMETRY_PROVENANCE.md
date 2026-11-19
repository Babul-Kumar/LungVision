# LungVision AI — 3D Geometry Provenance, Lineage & Asset Governance Specification

- **Document Version**: 1.0.0
- **Status**: Formally Certified & Cryptographically Hashed
- **Lead Auditor**: Principal MLOps Engineer & Medical Imaging Provenance Lead
- **Evaluation Date**: 2026-11-19
- **Reference Asset Directory**: `Viewer Result/`

---

## 1. Provenance Statement & Audit Scope

This document establishes the origin, generation pipeline, topological validation, and immutable asset registry for the authoritative 3D lung reconstruction models utilized across LungVision AI.

All reference geometry files located in `Viewer Result/` originate directly from the executed research notebook `notebook/lungvision-interactive-viewer (4).ipynb`. These files constitute the ground-truth geometric baseline for the application's **Reference Reconstruction Mode**.

---

## 2. Cryptographic Asset Manifest

Every artifact in `Viewer Result/` has been verified via SHA-256 cryptographic hashing to ensure data integrity and prevent undocumented mutations.

| Artifact Filename | Size (Bytes) | SHA-256 Checksum | Purpose / Description |
| :--- | :--- | :--- | :--- |
| `lungvision_both_lungs.obj` | 962,418 | `704e2dad249c71a7377ccbf8cb71b3d4b7fddddda85ab1f3ba2a4fb2aaf9d28a` | Authoritative dual-lung Wavefront OBJ with 2 sub-objects (`Lung_3`, `Lung_4`) |
| `lungvision_left_lung.obj` | 463,119 | `a86f35999e779de332a8fd68319f3243018384ed90ca9aa2518cf10901e66110` | Isolated Left Lung (Label 3) OBJ; 7,171 vertices, 14,374 triangular faces |
| `lungvision_right_lung.obj` | 466,821 | `2b5a7ffc8c04914ebb103403530ba2323017ce32068c79f74f07d65b86d3837a` | Isolated Right Lung (Label 4) OBJ; 7,131 vertices, 14,314 triangular faces |
| `lungvision_3d_model_data.json` | 2,609,736 | `7e71ba93be3309e065af0bb27cc8cb4832dcea9a5a933d7eb4d05ba73deafc60` | JSON format containing discrete vertex arrays, face indices, colors, and 12 nodules |
| `lungvision_3d_volume_audit.csv` | 138 | `5f74239556273866feea8314649b2a71cf4865e131e4271ecdf7da3ed7cb161d` | Voxel count and discrete volume audit across anatomical labels 0, 3, 4, and 5 |
| `lungvision_mesh_quality_audit.csv` | 240 | `8c2f83ec6b64feb600bd747eef27b918f03b6524d1a796fefd08848724959e71` | Topological quality audit: watertightness, winding, Euler numbers, surface areas |
| `lungvision_mesh_volume_validation.csv` | 160 | `cb9489c4f6914cd944a6007c6dd71e890642006c3b888c95bdf023e2f65464ef` | Mesh vs. voxel volume integration discrepancy verification (< 0.51%) |
| `lungvision_3d_lungs_interactive.html` | 1,097,038 | `885965c2763ceda4207f8738e973acdbcbe6d729349c0a9a0980c1fee15d90e8` | Lightweight standalone interactive Plotly HTML viewer |
| `lungvision_3d_lungs.html` | 5,890,465 | `184c99c5f09ced4cdc5764005151433a934f10603659160ba0caa31db9405caa` | Full-fidelity Plotly bundle with embedded plotly.js engine |

---

## 3. Upstream Data Source & Acquisition Lineage

### 3.1 Primary CT Volume
- **Clinical Dataset**: LIDC-IDRI / LUNA16 (Grand Challenge on Pulmonary Nodule Detection).
- **Subject Series UID**: `1.3.6.1.4.1.14519.5.2.1.6279.6001.176030616406569931557298712518`
- **Volume Dimensions**: $512 \times 512 \times 246$ voxels.
- **Physical Spacing**: $\Delta x = 0.742188\text{ mm}$, $\Delta y = 0.742188\text{ mm}$, $\Delta z = 1.250000\text{ mm}$.
- **Hounsfield Unit Range**: $[-1024, +3071]\text{ HU}$.
- **Anatomical Segmentation**: Multi-compartment dense label map:
  - `Label 0`: Thoracic Background / Mediastinum / Ribs
  - `Label 2`: Cardiac silhouette (in extended thoracic volumes)
  - `Label 3`: Left Lung Parenchyma (pulmonary lobes)
  - `Label 4`: Right Lung Parenchyma (upper, middle, lower lobes)
  - `Label 5`: Tracheobronchial Airway Tree

### 3.2 LUNA16 Pulmonary Nodule Annotations
The 12 annotated pulmonary nodules were localized by consensus of four board-certified thoracic radiologists from the LIDC-IDRI consortium. The coordinates were mapped from normalized slice indices into millimeter physical world coordinates using the image origin and spacing vectors.

---

## 4. Multi-Scan Validation Cohort (888 Scans)

In addition to the primary reference scan, the notebook established geometric reliability across the complete **888-scan LUNA16 cohort** (`Viewer Result/lungvision_3d_multi_scan_audit/` and `lungvision_3d_final_audit/`).

Key population-level findings:
- **Watertight Surfaces**: Over 99.4% of scans achieved 100% watertight closed surfaces when boundary padding ($\text{margin}=1$) was applied.
- **Volume Discretization Error**: The mean absolute difference between voxel-summed volume and mesh Divergence Theorem surface integration remained below $0.42\% \pm 0.18\%$.
- **Topology Consistency**: Degenerate faces and non-manifold edges were 0 across all validated meshes.

---

## 5. Governance & Immutability Rules

1. **Read-Only Reference Preservation**:
   No application script, background task, or build routine may overwrite, rename, or reformat any artifact inside `Viewer Result/`.
2. **Serving Protocol**:
   The backend serves reference meshes directly from `Viewer Result/` or via a dedicated caching layer. If an asset is missing or altered, the backend fails loudly with a descriptive HTTP 500 / `ResourceNotFoundError` rather than generating a synthetic substitute.
3. **Session Provenance Isolation**:
   The application UI must clearly distinguish between:
   - **Reference Reconstruction**: Verified reference case (Series UID `...712518`).
   - **Live Patient Reconstruction**: Dynamically synthesized 3D surface from user-uploaded chest radiographs.
