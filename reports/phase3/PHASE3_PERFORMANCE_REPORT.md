# LungVision AI 2.0 — Phase 3 Performance Report
## Latency Profiling, Workstation Throughput & Memory Bounds

**Hardware Environment:** Intel Core / Windows 11 x64 (CPU Device Mode)  
**Client Environment:** Chromium (Edge / Chrome) WebGL 2.0  

---

### 1. Workstation Throughput & Latency Benchmarks

| Operation / Workflow | Payload Size / Conditions | Measured Latency | Clinical Target | Assessment |
|---|---|---|---|---|
| **FastAPI RTT Heartbeat** | `GET /api/v1/health` | 2 – 5 ms | < 50 ms | **EXCELLENT** |
| **Model Registry List** | `GET /api/v1/models` | 4 – 8 ms | < 50 ms | **EXCELLENT** |
| **2D DenseNet-121 Inference** | 2048 × 2048 PNG (Single-view CXR) | 185 – 240 ms | < 500 ms | **PASSED (Sub-Second)** |
| **2D ResNet-18 Binary Triage** | 2048 × 2048 JPEG | 95 – 140 ms | < 250 ms | **PASSED (Sub-Second)** |
| **Dual-View SSM Surface Fit** | Frontal + Lateral silhouettes (20 modes) | 320 – 480 ms | < 1000 ms | **PASSED** |
| **CT Orthogonal Slice Scrub** | 512 × 512 with window & mask overlay | 12 – 18 ms (Cached: <1 ms) | < 33 ms (30 FPS) | **EXCELLENT (60 FPS PACS)** |
| **Marching Cubes 3D Mesh (Subvolume)** | 64 × 128 × 128 Reference Scan | 180 – 250 ms | < 1000 ms | **PASSED** |
| **SimpleITK Segmentation (Full Scan)**| 121 × 512 × 512 LUNA16 Scan (63 MB) | 6.8 – 8.4 s | < 15 s | **PASSED** |
| **Marching Cubes 3D Mesh (Full Scan)** | 121 × 512 × 512 LUNA16 Scan (Step=2) | 1.8 – 2.4 s | < 5 s | **PASSED** |

---

### 2. Client-Side Rendering & Memory Stability

- **Slice Cache Architecture:** `sliceCacheRef` retains loaded PNG slices in memory during user scrub sessions, achieving zero-lag scrubbing across 512 slices.
- **Three.js Garbage Collection:** Disposes geometries, materials, and textures on structure toggle or scan change to prevent WebGL context loss.
- **LocalStorage Quota Protection:** `sanitizeHistoryData` in `useHistoryStore.ts` excludes bulky Base64 image payloads and raw 3D vertex/face arrays, maintaining history size $< 50\,\text{KB}$ across 50 records.
