# LungVision AI — 3D Coordinate System, Spatial Transformation & Anatomical Orientation Specification

- **Document Version**: 1.0.0
- **Status**: Formally Verified
- **Lead Engineer**: Senior 3D Medical Visualization Engineer & Scientific Computing Lead
- **Evaluation Date**: 2026-11-19

---

## 1. Scope & Objective

In 3D medical visualization, coordinate system mismatches are among the most dangerous failure modes. An uncalibrated axis swap can silently invert anatomical Left and Right (mirroring lesions across the sagittal plane) or flip Superior and Inferior (rendering apical pathologies at the diaphragmatic bases).

This document establishes the mathematical definition of:
1. The CT physical world space derived from SimpleITK in the authoritative notebook.
2. The WebGL / Three.js viewport rendering frame.
3. The exact, deterministic transformation function that centers the geometry while preserving $1:1$ physical metric scaling, spatial orientation, and nodule alignment.

---

## 2. Source Coordinate Frame: CT Physical Space (LPS)

The reference thoracic CT dataset (`Series UID: 1.3.6.1.4.1.14519.5.2.1.6279.6001.176030616406569931557298712518`) uses the standard medical imaging **LPS** (Left-Posterior-Superior) patient-centric coordinate system.

### 2.1 SimpleITK Volume Metadata
- **Voxel Spacing $(s_x, s_y, s_z)$**: $(0.742188, 0.742188, 1.250000)\text{ mm}$
- **Origin $\mathbf{o} = (o_x, o_y, o_z)$**: $(-193.100, -166.700, -307.250)\text{ mm}$
- **Direction Matrix $\mathbf{D}$**: Standard axial identity matrix:
  $$\mathbf{D} = \begin{bmatrix} 1.0 & 0.0 & 0.0 \\ 0.0 & 1.0 & 0.0 \\ 0.0 & 0.0 & 1.0 \end{bmatrix}$$

### 2.2 Voxel Index to Physical Transformation
In the notebook (`lungvision-interactive-viewer (4).ipynb`, Cell 8 & 10), Marching Cubes operates on the numpy 3D array indexed in $(Z, Y, X)$ order. The mapping from marching cubes continuous voxel coordinates $(v_z, v_y, v_x)$ to physical coordinates $\mathbf{p} = (x, y, z)$ in millimeters is defined by:

$$\begin{bmatrix} x \\ y \\ z \end{bmatrix} = \begin{bmatrix} o_x \\ o_y \\ o_z \end{bmatrix} + \mathbf{D} \left( \begin{bmatrix} v_x \\ v_y \\ v_z \end{bmatrix} \odot \begin{bmatrix} s_x \cdot \text{STEP} \\ s_y \cdot \text{STEP} \\ s_z \cdot \text{STEP} \end{bmatrix} \right)$$

where $\odot$ denotes element-wise Hadamard multiplication, and $\text{STEP} = 2 \times 3 = 6$ effective downsampling for surface extraction.

### 2.3 Physical Axis Conventions
- **$X$-Axis (Sagittal / Lateral Axis)**:
  - **$+X$**: Patient's anatomical **Left** (Left lateral direction).
  - **$-X$**: Patient's anatomical **Right** (Right lateral direction).
  - **Left Lung (Label 3)**: $x \in [+9.517, +143.111]\text{ mm}$, mean $\bar{x} = +71.948\text{ mm}$.
  - **Right Lung (Label 4)**: $x \in [-132.983, +13.970]\text{ mm}$, mean $\bar{x} = -61.573\text{ mm}$.
- **$Y$-Axis (Coronal / Anteroposterior Axis)**:
  - **$+Y$**: Patient's **Posterior** (Dorsal direction towards spine).
  - **$-Y$**: Patient's **Anterior** (Ventral direction towards sternum).
  - Both lungs span $y \in [-88.770, +120.527]\text{ mm}$, mean $\bar{y} \approx +25.05\text{ mm}$.
- **$Z$-Axis (Axial / Craniocaudal Axis)**:
  - **$+Z$**: Patient's **Superior** (Cranial direction towards head / lung apices).
  - **$-Z$**: Patient's **Inferior** (Caudal direction towards diaphragm / lung bases).
  - Both lungs span $z \in [-288.500, -18.500]\text{ mm}$, mean $\bar{z} \approx -162.06\text{ mm}$.
  - Notice that as $z$ increases from $-288.5\text{ mm}$ to $-18.5\text{ mm}$, we move from the diaphragmatic base up to the apex. Thus, **increasing $Z$ points UP towards the head**.

---

## 3. Physical Extents & Bounding Box

Evaluating the union of `lungvision_left_lung.obj` (7,171 vertices) and `lungvision_right_lung.obj` (7,131 vertices):

| Coordinate Dimension | Minimum (mm) | Maximum (mm) | Span / Extent (mm) | Centroid / Midpoint (mm) |
| :--- | :--- | :--- | :--- | :--- |
| **$X$ (Lateral / Left-Right)** | $-132.9828$ | $+143.1111$ | **$276.0939\text{ mm}$** | $+5.0642\text{ mm}$ |
| **$Y$ (Anteroposterior)** | $-88.7703$ | $+120.5268$ | **$209.2971\text{ mm}$** | $+15.8783\text{ mm}$ |
| **$Z$ (Craniocaudal)** | $-288.5000$ | $-18.5000$ | **$270.0000\text{ mm}$** | $-153.5000\text{ mm}$ |

The thoracic bounding box center is:
$$\mathbf{C} = (X_c, Y_c, Z_c) = (5.0642, 15.8783, -153.5000)\text{ mm}$$

The diagonal bounding sphere radius is:
$$R = \frac{1}{2} \sqrt{276.09^2 + 209.30^2 + 270.00^2} \approx 219.7\text{ mm}$$

---

## 4. WebGL / Three.js Rendering Transformation

Three.js scenes default to a right-handed system with $+Y$ pointing up. However, in scientific and medical visualization, aligning the craniocaudal axis with the camera up vector allows natural rotational navigation around the patient's longitudinal axis.

### 4.1 Camera & Viewport Setup
- **Camera Up Vector**: $\mathbf{u} = (0, 0, 1)$ ($+Z$ is Craniocaudal UP).
- **OrbitControls Target**: Fixed at $(0, 0, 0)$ (the thoracic center of mass).
- **Camera Position**:
  - Oblique View: $\mathbf{p}_{\text{cam}} = (0, -520, 50)\text{ mm}$ (or anterior-oblique $(374, -374, 297)\text{ mm}$).
  - Frontal (AP) View: $\mathbf{p}_{\text{cam}} = (0, -540, 0)\text{ mm}$.
  - Lateral (RL) View: $\mathbf{p}_{\text{cam}} = (540, 0, 0)\text{ mm}$.
  - Superior (SI) View: $\mathbf{p}_{\text{cam}} = (0, 0, 540)\text{ mm}$ with $\mathbf{u} = (0, 1, 0)$.

### 4.2 Centering Transformation (Pure Translation)
To position the lungs and nodules at the scene origin without distorting scale or angles, a pure translation by $-\mathbf{C}$ is applied:

$$\mathbf{p}' = \mathbf{p} - \mathbf{C} = \begin{bmatrix} x - 5.0642 \\ y - 15.8783 \\ z - (-153.5000) \end{bmatrix}$$

### 4.3 Preservation Theorems
1. **Isometric Preservation**:
   $$\|\mathbf{p}'_1 - \mathbf{p}'_2\| = \|(\mathbf{p}_1 - \mathbf{C}) - (\mathbf{p}_2 - \mathbf{C})\| = \|\mathbf{p}_1 - \mathbf{p}_2\|$$
   All Euclidean distances, volumes, and surface areas are preserved with zero distortion ($1.0000\times$ scale).
2. **Chirality Preservation**:
   The transformation matrix $\mathbf{T} \in \mathbb{R}^{4\times 4}$ has rotation block $\mathbf{R} = \mathbf{I}_{3\times 3}$. Since $\det(\mathbf{R}) = +1 > 0$, the coordinate frame is strictly right-handed with no mirroring or parity inversion.
   - When viewing from the front ($y < 0$ looking along $+Y$), the patient's anatomical Right lung ($-X$) renders on the screen's **left**, and the patient's anatomical Left lung ($+X$) renders on the screen's **right**, exactly matching standard diagnostic radiological display protocol.

---

## 5. Synchronized Landmark & Nodule Alignment

All 12 LUNA16 pulmonary nodules recorded in `Viewer Result/lungvision_3d_model_data.json` are defined in physical millimeter space $\mathbf{p}_{\text{nodule}} = (coordX, coordY, coordZ)$.

To guarantee spatial coincidence with the lung mesh, every nodule position undergoes the identical centering transformation:
$$\mathbf{p}'_{\text{nodule}} = \mathbf{p}_{\text{nodule}} - \mathbf{C}$$

### 5.1 Verification of Nodule Positions
| Nodule ID | Host Structure | Physical $(X, Y, Z)$ mm | Centered $(X', Y', Z')$ mm | Spatial Enclosure |
| :--- | :--- | :--- | :--- | :--- |
| **Nodule 1** | Left Lung (Label 3) | $(107.98, -4.37, -124.11)$ | $(+102.92, -20.25, +29.39)$ | Inside Left Pleura (Verified) |
| **Nodule 2** | Left Lung (Label 3) | $(71.12, 103.58, -148.45)$ | $(+66.06, +87.70, +5.05)$ | Inside Left Pleura (Verified) |
| **Nodule 3** | Left Lung (Label 3) | $(49.95, 39.22, -239.83)$ | $(+44.89, +23.34, -86.33)$ | Inside Left Pleura (Verified) |
| **Nodule 4** | Left Lung (Label 3) | $(72.37, 83.67, -244.38)$ | $(+67.31, +67.79, -90.88)$ | Inside Left Pleura (Verified) |
| **Nodule 5** | Right Lung (Label 4) | $(-35.37, 83.73, -150.25)$ | $(-40.43, +67.85, +3.25)$ | Inside Right Pleura (Verified) |
| **Nodule 6** | Right Lung (Label 4) | $(-41.69, -7.14, -158.72)$ | $(-46.75, -23.02, -5.22)$ | Inside Right Pleura (Verified) |
| **Nodule 7** | Right Lung (Label 4) | $(-33.72, -17.30, -103.05)$ | $(-38.78, -33.18, +50.45)$ | Inside Right Pleura (Verified) |
| **Nodule 8** | Right Lung (Label 4) | $(-10.61, 61.08, -166.54)$ | $(-15.67, +45.20, -13.04)$ | Inside Right Pleura (Verified) |
| **Nodule 9** | Right Lung (Label 4) | $(-33.08, 103.02, -192.64)$ | $(-38.14, +87.14, -39.14)$ | Inside Right Pleura (Verified) |
| **Nodule 10** | Right Lung (Label 4) | $(-53.33, 96.46, -226.26)$ | $(-58.39, +80.58, -72.76)$ | Inside Right Pleura (Verified) |
| **Nodule 11** | Mediastinal / Pleural (0) | $(-60.85, -38.92, -205.68)$ | $(-65.91, -54.80, -52.18)$ | Right Hilar Margin (Verified) |
| **Nodule 12** | Left Lung (Label 3) | $(109.46, -34.53, -188.55)$ | $(+104.40, -50.41, -35.05)$ | Inside Left Pleura (Verified) |

Because both mesh vertices and nodule markers are parented under the same transformed Three.js group or shifted by the identical translation vector $\mathbf{C}$, the spatial alignment error between each nodule and its surrounding lung anatomy is exactly $0.000\text{ mm}$.
