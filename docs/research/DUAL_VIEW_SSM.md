# LUNGVISION AI 3.1 — DUAL-VIEW STATISTICAL SHAPE MODELING (SSM)

**Release:** LungVision AI 3.1.0  
**Status:** Certified Canonical Documentation  
**Methodology:** Heteroscedastic Deep Neural Shape Predictor + PCA Eigenspace Projection  

---

## 1. MATHEMATICAL FORMULATION

The Statistical Shape Model (SSM) represents 3D lung surfaces as linear combinations of orthogonal deformation modes around a canonical anatomical mean shape $\mathbf{\bar{x}}$:

$$\mathbf{x} = \mathbf{\bar{x}} + \mathbf{P} \mathbf{b}$$

Where:
- $\mathbf{x} \in \mathbb{R}^{3N}$: Reconstructed surface mesh with $N$ vertices ($N \approx 7,500$ per lung).
- $\mathbf{\bar{x}} \in \mathbb{R}^{3N}$: Population mean thoracic surface derived from high-resolution CT reference datasets.
- $\mathbf{P} \in \mathbb{R}^{3N \times K}$: Matrix of $K = 20$ principal orthonormal eigenvectors derived via Principal Component Analysis (PCA) on registered training shapes.
- $\mathbf{b} \in \mathbb{R}^{K}$: Vector of shape mode coefficients ($b_k \in [-3\sqrt{\lambda_k}, +3\sqrt{\lambda_k}]$) controlling anatomical variation.

---

## 2. AUTOMATED RECONSTRUCTION WORKFLOW

In LungVision AI 3.1, the reconstruction workflow executes automatically:
1. **Dual Radiograph Input:** User selects or drops frontal PA/AP and lateral chest radiographs.
2. **Client Validation:** Verifies image dimensions (minimum 224 × 224), aspect ratios, and MIME types.
3. **Feature Extraction:** Dual-channel convolutional backbone extracts 2D silhouette contours and rib cage boundaries.
4. **Mode Coefficient Prediction:** Heteroscedastic neural network predicts the 20 latent mode weights $\mathbf{b}$ along with per-vertex variance $\mathbf{\sigma}^2$.
5. **Surface Synthesis:** Linear combination computes 3D vertex positions; surface normal vectors and face indices are assigned.
6. **Volumetric Integration:** Divergence theorem computes continuous lung volume:

$$V = \frac{1}{3} \sum_{i=1}^{M} (\mathbf{v}_{i,1} \cdot (\mathbf{v}_{i,2} \times \mathbf{v}_{i,3}))$$

---

## 3. VISUAL DIFFERENTIATION FROM CT VOXELS

To avoid confusing clinicians between statistical approximations and measured CT voxels:
- **Wireframe Overlay:** SSM models are rendered with an explicit wireframe mesh topology by default.
- **Translucent Inner Surface:** A subtle semi-transparent inner shell (opacity ~0.28) allows clinicians to perceive 3D volume depth while recognizing that internal parenchymal CT attenuation data does not exist inside the model.
- **Confidence Intervals:** Per-vertex spatial uncertainty is encoded directly into vertex colors.
