# Dual-View Statistical Shape Model (SSM) 3D Reconstruction Audit

**Module:** Dual-View CXR Research Lab  
**Date:** 2026-11-24  
**Audit Standard:** Modality Decoupling, Parametric PCA Eigenmode Deformation, and Scientific Visualization  

---

## 1. Modality Independence Guarantee

A critical architectural requirement is that the **Dual-View SSM 3D Reconstruction** pipeline remains strictly decoupled from the **3D CT Volumetric Workstation**:
- **CT Workstation:** Computes dense volumetric reconstructions from thousands of voxels using SimpleITK and Marching Cubes, rendered as solid opaque anatomical meshes.
- **SSM Lab:** Performs parametric 3D shape estimation from orthogonal 2D chest radiographs (Frontal PA + Lateral LL) using a 20-mode Statistical Shape Model derived from principal component analysis (PCA), rendered as a scientific dual-layer wireframe.

At no point does the Dual-View SSM pipeline substitute or reuse CT Marching Cubes meshes.

---

## 2. Statistical Shape Model Mathematical Formulation

The reconstructed 3D surface $S(\mathbf{b})$ is parameterized by the mean shape $\bar{\mathbf{s}}$ and eigenmodes $\mathbf{P}$:
$$S(\mathbf{b}) = \bar{\mathbf{s}} + \sum_{i=1}^{k} b_i \sqrt{\lambda_i} \mathbf{p}_i$$
Where:
- $\bar{\mathbf{s}} \in \mathbb{R}^{3N}$: Mean shape coordinate vector ($N = 6,737$ baseline vertices / $14,302$ high-resolution vertices).
- $\mathbf{p}_i$: $i$-th orthogonal eigenvector of the shape covariance matrix.
- $\lambda_i$: Eigenvalue indicating variance along mode $i$.
- $b_i \in [-3.0, +3.0]$: Dimensionless deformation weight controlled via UI sliders.

---

## 3. Visual System & Three.js Implementation

The SSM 3D Reconstruction Viewer (`frontend/src/features/xray/SSM3DReconstructionViewer.tsx`) implements the approved scientific aesthetic:
- **Canvas Background:** Deep clinical navy (`#090314`).
- **Right Lung:** Vibrant Amber Gold wireframe (`#FBBF24`) over deep translucent body (`#D97706`).
- **Left Lung:** Vibrant Cyan wireframe (`#38BDF8`) over deep cyan translucent body (`#0284C7`).
- **Translucency Slider:** Dynamically adjusts internal volume opacity ($0.12 \le \alpha \le 0.95$).
- **Zero Point-Cloud Noise:** Verified zero `THREE.Points` or loose nodule points in the SSM scene graph.

Screenshot Evidence:
- Frontal Radiograph 3D SSM: [18_ssm_frontal_reconstruction.png](file:///C:/Users/babul/.gemini/antigravity/brain/3a53d896-75b5-4844-9385-f403f0e097be/18_ssm_frontal_reconstruction.png)
- Lateral Radiograph 3D SSM: [19_ssm_lateral_reconstruction.png](file:///C:/Users/babul/.gemini/antigravity/brain/3a53d896-75b5-4844-9385-f403f0e097be/19_ssm_lateral_reconstruction.png)
