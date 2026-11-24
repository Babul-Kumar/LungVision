# CT Volumetric Segmentation & Multi-Planar Reconstruction (MPR) Audit

**Module:** 3D CT Volumetric Workstation & 2D MPR Slicing Engine  
**Date:** 2026-11-24  
**Audit Standard:** DICOM LPS Coordinate Roundtrip, SimpleITK Pipeline Architecture, and Orthogonal Cross-Sectional Geometry  

---

## 1. Classical Image Processing Architecture (SimpleITK)

LungVision AI's CT segmentation pipeline is explicitly built on **deterministic classical biomedical image processing**, completely decoupled from the 2D deep learning neural networks.

### Detailed Pipeline Flow (`backend/app/services/ct/mesh_service.py`):
1. **HU Radiodensity Windowing:**
   - Evaluates raw linear attenuation coefficients scaled to Hounsfield Units:
     $$HU = 1000 \times \frac{\mu - \mu_{\text{water}}}{\mu_{\text{water}} - \mu_{\text{air}}}$$
   - Segmented attenuation window: **-1024 HU to -380 HU** (`sitk.BinaryThreshold`).
2. **Connected Component Labeling:**
   - Contiguous 3D voxels sharing air density are clustered using `sitk.ConnectedComponent(air)`.
   - Components are sorted by size with `sitk.RelabelComponent(cc)`.
3. **Scanner Bed & Gantry Air Rejection:**
   - A margin rim filter (`border_margin = max(4, 0.015 * min(X, Y))`) eliminates non-thoracic air touching the axial outer perimeter (room air, CT bore boundary, and posterior patient cushion table).
4. **DICOM LPS Sagittal Partitioning:**
   - Physical X coordinates are mapped via origin, voxel spacing, and direction cosines:
     $$X_{\text{phys}} = \text{Origin}_x + (\text{Dir}_{0,0} \times \text{Col} \times \text{Spacing}_x)$$
   - In accordance with DICOM LPS standards, patient anatomical Right is assigned to Label 4 (Amber Gold) and patient anatomical Left is assigned to Label 3 (Royal Blue).
5. **Morphological Hole-Filling:**
   - 3D binary hole filling (`ndimage.binary_fill_holes`) and closing (`ndimage.binary_closing`) eliminate internal flow voids caused by pulmonary veins and bronchi, producing watertight surfaces for Marching Cubes mesh generation.

---

## 2. Multi-Planar Reconstruction (MPR) Verification

The 2D MPR orthogonal slice extraction engine (`backend/app/services/ct/slice_service.py`) was verified across all three anatomical planes:

```
================================================================================
VIEW PLANE   SLICE AXIS   ROWS (Y)        COLS (X)        VERIFIED ANATOMICAL LABELS
================================================================================
Axial        Z (Depth)    Posterior (Y)   Right / Left (X) L (Left) / R (Right), A (Ant) / P (Post)
Coronal      Y (Frontal)  Superior (Z)    Right / Left (X) S (Sup) / I (Inf), R (Right) / L (Left)
Sagittal     X (Lateral)  Superior (Z)    Anterior (Y)     S (Sup) / I (Inf), A (Ant) / P (Post)
================================================================================
```

### Color Token & Transparency Consistency:
- **Patient Right Lung (Label 4):** Dark Amber (`RGB 255, 140, 0` / `#F59E0B`), rendered on the viewer's left side in coronal view (anatomical radiological convention).
- **Patient Left Lung (Label 3):** Royal Blue (`RGB 65, 105, 225` / `#3B82F6`), rendered on the viewer's right side in coronal view.
- **Trachea / Airways (Label 5):** Lime Green / Gold (`RGB 50, 205, 50`).
- **Heart Contour (Label 2):** Crimson / Rose (`RGB 225, 29, 72`).
- **Blending Factor:** $\alpha = 0.35$ for transparent anatomical overlay over raw CT attenuation.

Screenshot Evidence:
- Coronal View: [13_ct_coronal_mpr.png](file:///C:/Users/babul/.gemini/antigravity/brain/3a53d896-75b5-4844-9385-f403f0e097be/13_ct_coronal_mpr.png)
- Axial View: [14_ct_axial_mpr.png](file:///C:/Users/babul/.gemini/antigravity/brain/3a53d896-75b5-4844-9385-f403f0e097be/14_ct_axial_mpr.png)
- Sagittal View: [15_ct_sagittal_mpr.png](file:///C:/Users/babul/.gemini/antigravity/brain/3a53d896-75b5-4844-9385-f403f0e097be/15_ct_sagittal_mpr.png)
