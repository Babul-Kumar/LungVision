# LungVision AI — 3D Viewer Implementation, Three.js Architecture & Controls Guide

- **Document Version**: 1.0.0
- **Status**: Synchronized & Operational
- **Lead Developer**: Senior Three.js / WebGL Developer & Frontend Systems Architect
- **Evaluation Date**: 2026-11-19

---

## 1. System Architecture Overview

The LungVision AI 3D visualization subsystem renders high-fidelity thoracic geometry directly inside the web browser via WebGL and Three.js (`three: ^0.170.0`).

To resolve the historical visual and geometric mismatch between research notebooks and the clinical frontend, the application incorporates a unified rendering architecture with explicit mode segregation:

```mermaid
flowchart TD
    subgraph Storage["Authoritative Geometry (Viewer Result/)"]
        OBJ["Wavefront OBJs\n(both_lungs, left_lung, right_lung)"]
        JSON["lungvision_3d_model_data.json\n(14,302 vertices, 12 nodules)"]
        CSV["Audit CSVs\n(Volume & Quality Validations)"]
    end

    subgraph Backend["FastAPI Backend (backend/app/api/v1/ct.py)"]
        RefMeshEndpoint["/api/v1/ct/reference/mesh"]
        RefDataEndpoint["/api/v1/ct/reference/model-data"]
        RefMetricsEndpoint["/api/v1/ct/reference/metrics"]
        LiveEndpoint["/api/v1/reconstruction/dual-view"]
    end

    subgraph Frontend["React 18 + Three.js Frontend"]
        Viewer["SSM3DReconstructionViewer / ThreeMeshCanvas"]
        HUD["Clinical Overlay & HUD Controls"]
        Shader["Physically-Based Shaders (MeshPhysicalMaterial)"]
    end

    OBJ --> RefMeshEndpoint
    JSON --> RefDataEndpoint
    CSV --> RefMetricsEndpoint

    RefMeshEndpoint --> Viewer
    RefDataEndpoint --> Viewer
    LiveEndpoint -.-> Viewer

    Viewer --> HUD
    Viewer --> Shader
```

---

## 2. Visual Replication of the Research Notebook

The application reproduces the notebook's signature visual presentation with absolute fidelity:

### 2.1 Color & Material Specification
```typescript
// Left Lung Material (Label 3) — Signature Royal Blue
const leftLungMaterial = new THREE.MeshPhysicalMaterial({
  color: 0x4169e1, // Royal Blue (#4169E1)
  roughness: 0.35,
  metalness: 0.05,
  clearcoat: 0.60,
  clearcoatRoughness: 0.15,
  transmission: 0.12,
  ior: 1.34,
  transparent: true,
  opacity: leftOpacity, // Default 0.65
  wireframe: isWireframe,
  side: THREE.DoubleSide,
});

// Right Lung Material (Label 4) — Signature Orange
const rightLungMaterial = new THREE.MeshPhysicalMaterial({
  color: 0xffa500, // Vibrant Orange (#FFA500)
  roughness: 0.35,
  metalness: 0.05,
  clearcoat: 0.60,
  clearcoatRoughness: 0.15,
  transmission: 0.12,
  ior: 1.34,
  transparent: true,
  opacity: rightOpacity, // Default 0.65
  wireframe: isWireframe,
  side: THREE.DoubleSide,
});
```

### 2.2 Studio Lighting Rig
To match Plotly's clear omnidirectional shading without harsh shadows:
- **Ambient Light**: `0xffffff`, intensity `0.65` for soft diffuse baseline illumination.
- **Key Light**: Directional light at `(250, -350, 400)`, intensity `1.20`, warm white (`0xfffbeb`).
- **Fill Light**: Directional light at `(-250, 350, -200)`, intensity `0.80`, cool daylight (`0xe0e7ff`).
- **Rim / Contour Light**: Directional light at `(0, 400, 300)`, intensity `0.60`, warm amber (`0xf59e0b`).

### 2.3 Camera & Perspective Synchronization
- **Camera Field of View**: $45^\circ$, near plane $1.0\text{ mm}$, far plane $4,000.0\text{ mm}$.
- **Up Vector**: $\mathbf{u} = (0, 0, 1)$ ($+Z$ Craniocaudal axis pointing UP).
- **Default Oblique Position**: $\mathbf{p} = (0, -520, 50)\text{ mm}$ framed to show both pulmonary lobes and the anterior costodiaphragmatic recesses.
- **Controls**: `OrbitControls` with smooth damping (factor $0.05$), bounded distance ($60\text{ mm} - 2500\text{ mm}$), and continuous target tracking at $(0, 0, 0)$.

---

## 3. Interactive Clinical Controls

The viewer HUD provides comprehensive inspection controls:

1. **Independent Opacity Sliders**:
   - `Left Lung Opacity`: Slider $0.00$ to $1.00$ (default $0.65$).
   - `Right Lung Opacity`: Slider $0.00$ to $1.00$ (default $0.65$).
2. **Individual Visibility Toggles**:
   - Toggle Left Lung visibility on/off independently.
   - Toggle Right Lung visibility on/off independently.
   - Toggle LUNA16 Pulmonary Nodules on/off.
3. **Wireframe Mode**:
   - Toggles triangular mesh tessellation to inspect surface triangulation density and watertight edge connectivity.
4. **Interactive Landmark / Nodule Markers**:
   - Renders all 12 LUNA16 nodules at their physical millimeter positions.
   - Nodules residing in the Left Lung render in `crimson` with white borders; nodules in the Right Lung render in `red-orange`.
   - Hover raycasting detects cursor proximity and displays a floating HUD tooltip showing:
     - Nodule ID (e.g., `Nodule 1`)
     - Physical Diameter (e.g., `4.67 mm`)
     - Host Structure (e.g., `Left Lung (Label 3)`)
     - Exact $(X, Y, Z)$ spatial millimeter coordinates.
5. **Standardized Anatomical View Presets**:
   - **AP (Anterior-Posterior)**: Frontal chest view ($\mathbf{p} = (0, -540, 10)$).
   - **PA (Posterior-Anterior)**: Dorsal chest view ($\mathbf{p} = (0, 540, 10)$).
   - **RL (Right Lateral)**: Right lateral profile ($\mathbf{p} = (540, 0, 10)$).
   - **LL (Left Lateral)**: Left lateral profile ($\mathbf{p} = (-540, 0, 10)$).
   - **SI (Superior-Inferior)**: Top-down apical view ($\mathbf{p} = (0, 0, 540)$).
   - **Oblique / Reset**: Standard anterior-oblique perspective.
6. **Auto-Rotation Mode**:
   - Smooth $360^\circ$ continuous orbit around the craniocaudal longitudinal axis for presentation and review.

---

## 4. Backend Service Endpoints

The FastAPI backend exposes dedicated endpoints under `/api/v1/ct/reference/`:

| HTTP Method | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/ct/reference/mesh?structure=lungs` | Streams `lungvision_both_lungs.obj` (14,302 vertices, 28,688 faces) |
| `GET` | `/api/v1/ct/reference/mesh?structure=left_lung` | Streams `lungvision_left_lung.obj` (7,171 vertices, 14,374 faces) |
| `GET` | `/api/v1/ct/reference/mesh?structure=right_lung` | Streams `lungvision_right_lung.obj` (7,131 vertices, 14,314 faces) |
| `GET` | `/api/v1/ct/reference/model-data` | Serves `lungvision_3d_model_data.json` with mesh arrays and 12 nodules |
| `GET` | `/api/v1/ct/reference/metrics` | Returns validated volumetric, quality, and topological metrics |

---

## 5. WebGL Lifecycle & Memory Management

To prevent WebGL context leaks during rapid clinical navigation:
- `ResizeObserver` monitors container resizing and updates projection matrices.
- Component unmounting triggers systematic disposal of:
  - `geometry.dispose()`
  - `material.dispose()`
  - Textures and render buffers
  - WebGL context release and DOM element removal
  - Animation frame cancellation via `cancelAnimationFrame`.
