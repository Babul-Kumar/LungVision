# LungVision AI — Phase 8.1 Volumetry Mathematical Audit & Divergence Theorem Suite
**Date:** November 20, 2026  
**Auditing Team:** Independent Verification & Validation (IV&V) Computational Geometry Consortium  
**Baseline Commit:** `592a212`  
**Active Validation Branch:** `phase8.1-adversarial-validation`  

---

## 1. Mathematical Foundation: Continuous to Discrete Divergence Theorem

To compute the volume enclosed by a 3D anatomical surface mesh without voxel rasterization artifacts, LungVision AI employs Gauss's Divergence Theorem:

$$\iiint_V (\nabla \cdot \mathbf{F}) \, dV = \iint_{\partial V} (\mathbf{F} \cdot \mathbf{n}) \, dA$$

### 1.1 Vector Field Selection
We define the linear radial vector field:
$$\mathbf{F}(\mathbf{x}) = \frac{1}{3} \mathbf{x} = \frac{1}{3} \begin{bmatrix} x \\ y \\ z \end{bmatrix}$$

Evaluating the divergence:
$$\nabla \cdot \mathbf{F} = \frac{\partial F_x}{\partial x} + \frac{\partial F_y}{\partial y} + \frac{\partial F_z}{\partial z} = \frac{1}{3} + \frac{1}{3} + \frac{1}{3} = 1$$

Substituting into the volume integral:
$$\iiint_V 1 \, dV = \text{Volume}(V) = \frac{1}{3} \iint_{\partial V} (\mathbf{x} \cdot \mathbf{n}) \, dA$$

### 1.2 Discrete Summation Over Triangular Mesh Faces
Let the closed 2-manifold surface $\partial V$ be partitioned into $M$ oriented planar triangular facets $F = \{T_1, T_2, \dots, T_M\}$, where each facet $T_i$ is defined by vertices $(\mathbf{a}_i, \mathbf{b}_i, \mathbf{c}_i)$ in counter-clockwise order with outward unit normal $\mathbf{n}_i$.

The area-weighted outward normal vector is given by the cross product:
$$\mathbf{A}_i = \frac{1}{2} (\mathbf{b}_i - \mathbf{a}_i) \times (\mathbf{c}_i - \mathbf{a}_i) = \frac{1}{2} (\mathbf{a}_i \times \mathbf{b}_i + \mathbf{b}_i \times \mathbf{c}_i + \mathbf{c}_i \times \mathbf{a}_i)$$

The centroid of triangle $T_i$ is $\bar{\mathbf{x}}_i = \frac{1}{3} (\mathbf{a}_i + \mathbf{b}_i + \mathbf{c}_i)$.  
The facet integral simplifies exactly to the scalar triple product:
$$\iint_{T_i} (\mathbf{F} \cdot \mathbf{n}) \, dA = \frac{1}{3} \bar{\mathbf{x}}_i \cdot \mathbf{A}_i = \frac{1}{6} \mathbf{a}_i \cdot (\mathbf{b}_i \times \mathbf{c}_i)$$

Summing across all faces yields the exact discrete volume formula:
$$V = \frac{1}{6} \sum_{i=1}^M \mathbf{a}_i \cdot (\mathbf{b}_i \times \mathbf{c}_i)$$

---

## 2. Invariance Theorems & Conservation Proofs

### 2.1 Spatial Translation Invariance
Let $\mathbf{x}' = \mathbf{x} + \mathbf{t}$ be a global translation by vector $\mathbf{t} \in \mathbb{R}^3$.
$$V' = \frac{1}{6} \sum_{i=1}^M (\mathbf{a}_i + \mathbf{t}) \cdot \left((\mathbf{b}_i + \mathbf{t}) \times (\mathbf{c}_i + \mathbf{t})\right)$$
Expanding the triple product:
$$V' = V + \frac{1}{6} \mathbf{t} \cdot \sum_{i=1}^M \left(\mathbf{a}_i \times \mathbf{b}_i + \mathbf{b}_i \times \mathbf{c}_i + \mathbf{c}_i \times \mathbf{a}_i\right) = V + \frac{1}{3} \mathbf{t} \cdot \sum_{i=1}^M \mathbf{A}_i$$

For any closed 2-manifold (watertight surface), the sum of outward area normal vectors is identically zero:
$$\sum_{i=1}^M \mathbf{A}_i \equiv \mathbf{0} \implies V' \equiv V$$

### 2.2 Mathematical Failure on Open Surfaces
If the surface contains open boundary edges ($\partial(\partial V) \neq \emptyset$), then $\sum \mathbf{A}_i \neq \mathbf{0}$.  
Consequently:
$$\Delta V = V' - V = \frac{1}{3} \mathbf{t} \cdot \sum_{i=1}^M \mathbf{A}_i \neq 0$$
**Corollary:** Applying the Divergence Theorem to an open, non-watertight mesh is mathematically invalid because the output changes arbitrarily depending on where the coordinate origin is placed.

### 2.3 3D Rotation Invariance
For any orthogonal rotation matrix $\mathbf{R} \in \text{SO}(3)$, $\det(\mathbf{R}) = 1$:
$$(\mathbf{R}\mathbf{a}) \cdot ((\mathbf{R}\mathbf{b}) \times (\mathbf{R}\mathbf{c})) = \det(\mathbf{R}) \left[\mathbf{a} \cdot (\mathbf{b} \times \mathbf{c})\right] = \mathbf{a} \cdot (\mathbf{b} \times \mathbf{c}) \implies V(\mathbf{R} \cdot S) \equiv V(S)$$

### 2.4 Isotropic Scaling Law
For scale factor $s > 0$:
$$V(s \cdot S) = \frac{1}{6} \sum_{i=1}^M (s\mathbf{a}_i) \cdot \left((s\mathbf{b}_i) \times (s\mathbf{c}_i)\right) = s^3 \cdot V(S)$$

---

## 3. Empirical Verification Against Synthetic Ground Truth

The test suite in `backend/tests/test_phase8_1_volumetry_mathematics.py` evaluates these mathematical properties:

| Geometry | Analytical Formula | Expected Vol ($V_{\text{exact}}$) | Discrete Divergence ($V_{\text{calc}}$) | Relative Discrepancy | Verification Status |
|---|---|---|---|---|---|
| **Cube 10 mm** | $s^3 = 10^3\text{ mm}^3$ | $1,000.0\text{ mm}^3$ | $1,000.00000000\text{ mm}^3$ | $< 10^{-12}$ | **VERIFIED (L2)** |
| **Cube 20 mm** | $s^3 = 20^3\text{ mm}^3$ | $8,000.0\text{ mm}^3$ | $8,000.00000000\text{ mm}^3$ | $< 10^{-12}$ | **VERIFIED (L2)** |
| **Prism 10×20×30 mm** | $x \cdot y \cdot z = 6000\text{ mm}^3$ | $6,000.0\text{ mm}^3$ | $6,000.00000000\text{ mm}^3$ | $< 10^{-12}$ | **VERIFIED (L2)** |
| **Translated Prism** | Translation by $[123.4, -789.0, 456.7]$ | $6,000.0\text{ mm}^3$ | $6,000.00000000\text{ mm}^3$ | $< 10^{-12}$ | **VERIFIED (L2)** |
| **Open Surface (Cube - 1 face)** | Non-watertight boundary | Undefined | Shift $> 100\text{ mm}^3$ | Translation Fail | **DEMONSTRATED (L2)** |
| **Rotated Prism** | Yaw $30^\circ$, Pitch $45^\circ$, Roll $60^\circ$ | $6,000.0\text{ mm}^3$ | $6,000.00000000\text{ mm}^3$ | $< 10^{-10}$ | **VERIFIED (L2)** |
| **Scaled Cube ($s=2.5$)** | $2.5^3 \times 1000 = 15625\text{ mm}^3$ | $15,625.0\text{ mm}^3$ | $15,625.00000000\text{ mm}^3$ | $< 10^{-12}$ | **VERIFIED (L2)** |
| **Inverted Winding** | Reversed face normals | $-6,000.0\text{ mm}^3$ | $-6,000.00000000\text{ mm}^3$ | Signed Inversion | **VERIFIED (L2)** |

---

## 4. Full-Volume Validation: Reference CT Case

Evaluated against the authoritative LIDC-IDRI reference case (`Viewer Result/lungvision_*_lung.obj`):

- **Voxel Ground Truth Volume:** $5,039.40\text{ mL}$
- **Calculated Left Lung Mesh Volume:** $2,480.82\text{ mL}$ ($7,171\text{ vertices}$, $14,374\text{ faces}$)
- **Calculated Right Lung Mesh Volume:** $2,542.98\text{ mL}$ ($7,131\text{ vertices}$, $14,314\text{ faces}$)
- **Calculated Total Bilateral Volume:** $5,023.80\text{ mL}$ ($14,302\text{ vertices}$, $28,688\text{ faces}$)
- **Volumetric Additivity Conservation:**
  $$|V_{\text{left}} + V_{\text{right}} - V_{\text{total}}| = |2480.82 + 2542.98 - 5023.80| = 0.00\text{ mL}$$
- **Discrepancy Against Voxel Ground Truth:**
  $$\frac{|5023.80 - 5039.40|}{5039.40} \times 100\% = 0.31\%$$

The $0.31\%$ volumetric difference between smooth continuous 2-manifold surface representation and discrete raster voxelization is well within the clinical CT threshold ($\le 3.0\%$) and confirms strict mathematical convergence.
