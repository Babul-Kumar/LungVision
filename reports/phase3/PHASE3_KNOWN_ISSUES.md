# LungVision AI 2.0 — Phase 3 Known Issues & Boundaries
## Scientific Disclosures, Technical Limitations & Operational Scope

**System Status:** Stable Medical Research Prototype  
**Audience:** Radiologists, Computer Vision Researchers, Clinical QA Engineers  

---

### 1. Known Technical Boundaries & Mitigations

#### 1. Statistical Shape Model (SSM) 3D Surface Reconstruction
- **Nature of Model:** The dual-view 3D SSM pipeline reconstructs continuous macroscopic organ boundary surfaces based on prior shape distributions and radiographic silhouettes.
- **Limitation:** It does **NOT** synthesize true internal Hounsfield Unit densities, parenchymal texture, or cross-sectional pathology.
- **Safety Mitigation:** A prominent banner is enforced across all Dual-View CXR interfaces: *"Estimated Anatomical Surface Reconstruction — Not a CT Scan. Strictly for research use."*

#### 2. Subvolume CT Scans & Absent Anatomical Structures
- **Nature of Imaging:** Targeted thoracic subvolumes (such as 80 mm localized LUNA16 scans centered on nodules) frequently omit the cardiac silhouette or upper trachea.
- **Limitation:** Attempting to extract Heart (Label 2) on a subvolume that only contains mid-lung parenchyma yields 0 voxels.
- **Safety Mitigation:** Instead of reporting an alarming red `FAILED` status, the topology auditor identifies `voxel_count == 0` and reports `UNVERIFIED (Outside Subvolume)` with clear clinical context.

#### 3. Client Storage Quotas & PHI Handling
- **Nature of Web Storage:** Browser `sessionStorage` and `localStorage` enforce a strict 5–10 MB domain quota.
- **Limitation:** Storing raw high-resolution radiograph images or uncompressed 3D mesh arrays would immediately cause a browser `QuotaExceededError`.
- **Safety Mitigation:** `sanitizeHistoryData` automatically strips Base64 images and vertex arrays from audit log entries while preserving diagnostic predictions, threshold classifications, and volumetrics.

---

### 2. Clinical Research Disclaimer

LungVision AI is an experimental AI research prototype developed for educational, benchmarking, and investigative purposes. It is not cleared as a primary diagnostic medical device (FDA 510(k) or CE mark). Clinical triage decisions must always be confirmed by a licensed radiologist or medical imaging specialist.
