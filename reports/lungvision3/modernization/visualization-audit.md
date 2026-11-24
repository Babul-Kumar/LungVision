# LUNGVISION AI 3.1 — 3D CT VISUALIZATION & HEART FRAMING AUDIT

**Release:** LungVision AI 3.1.0  
**Date:** 2026-11-24  
**Audit Target:** WebGL Three.js Rendering, Camera Reframing, Heart Mesh Quality & Organ Isolation  

---

## 1. ROOT CAUSE OF PRIOR VISUALIZATION DEFECTS

Prior releases exhibited reports where the heart mesh appeared tiny or difficult to inspect when selected alone. Engineering investigation revealed two root causes:

1. **Static Camera Distance Clamp:**
   In `ThreeMeshCanvas.tsx`, the camera distance calculation contained an artificial floor:
   ```javascript
   cameraDist = Math.max(cameraDist, 250);
   ```
   For a small organ like the heart (span ~25 mm), an optimal camera distance to fill ~70% of the viewport is approximately 40–50 mm. The 250 mm clamp forced the camera 5 to 6 times too far away, making the heart appear as a distant small object.

2. **Absence of Dynamic Camera Reframing on Organ Switch:**
   When switching between structures (`lungs` -> `heart` -> `airways`), the canvas toggled mesh visibility but never repositioned the camera or controls target. The camera remained targeted on the center of the entire thoracic subvolume rather than centering on the isolated organ.

---

## 2. PERMANENT ARCHITECTURAL FIXES

### 2.1 Dynamic Bounding-Box Camera Reframing (`reframeCameraToStructure`)
Implemented in `ThreeMeshCanvas.tsx`:
```typescript
const reframeCameraToStructure = useCallback((currentStructure: string) => {
  if (!cameraRef.current || !controlsRef.current) return;
  const camera = cameraRef.current;
  const controls = controlsRef.current;

  const targetBox = new THREE.Box3();
  let hasTarget = false;

  if (currentStructure === 'heart' && heartRef.current && heartRef.current.visible) {
    targetBox.setFromObject(heartRef.current);
    hasTarget = true;
  } else if (currentStructure === 'airways' && airwayRef.current && airwayRef.current.visible) {
    targetBox.setFromObject(airwayRef.current);
    hasTarget = true;
  } // ... handles left_lung, right_lung, bilateral lungs, all_organs

  if (!hasTarget || targetBox.isEmpty()) return;

  const center = targetBox.getCenter(new THREE.Vector3());
  const size = targetBox.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 20);
  const fov = camera.fov * (Math.PI / 180);
  const optimalDist = Math.max(Math.abs(maxDim / (2 * Math.tan(fov / 2))) * 1.35, 35);

  controls.target.copy(center);
  camera.position.set(center.x, center.y - optimalDist, center.z + optimalDist * 0.42);
  camera.updateProjectionMatrix();
  controls.update();
}, []);
```

### 2.2 Solid Anatomical Material & Zero Floating Dots
- **Heart Material:** Solid MeshStandardMaterial with deep crimson burgundy shading (`0xbe123c`), roughness 0.32, metalness 0.08, and `THREE.DoubleSide` to prevent backface culling artifacts.
- **Suppression of Point Clouds:** The scene graph traversal strictly suppresses any Three.js `Points` objects or nodule spheres when isolating non-parenchymal structures (heart and airways).
- **Smooth Surface:** Marching cubes with `pad_boundary=True` eliminates terracing and produces a watertight, manifold surface (1,060 vertices, 2,116 triangular faces).

### 2.3 Educational Reference Anatomy Disclosure
When displaying the heart mesh for targeted nodule scans whose physical subvolume does not enclose the mediastinum, `CTExplorerPage.tsx` renders an explicit educational notice:
> **Cardiac Reference Notice (Educational / Spatial Context):** Targeted nodule scan is an 80 mm thoracic subvolume centered on pulmonary nodule targets. The verified Reference Cardiac Anatomy model is registered into mediastinal alignment for spatial reference. It is not derived from patient-specific CT segmentation.
