# LUNGVISION AI 3.1 — SECURITY, PRIVACY & GOVERNANCE AUDIT

**Release:** LungVision AI 3.1.0  
**Date:** 2026-11-24  
**Audit Target:** HIPAA Compliance Alignment, CORS Hardening, Input Sanitization & Data Protection  

---

## 1. ZERO PHI RETENTION & IN-MEMORY PRIVACY

LungVision AI 3.1 operates strictly under a Zero Protected Health Information (PHI) retention architecture:
1. **Volatile Ingest Only:** Medical radiograph images uploaded for classification or 3D reconstruction are processed in ephemeral memory buffers.
2. **Immediate Temp File Destruction:** Temporary files created for multi-view processing are cleaned up immediately via `shutil` and Python context managers upon response dispatch.
3. **No External Cloud Leakage:** Neural network inference executes entirely on the local FastAPI PyTorch runtime. No diagnostic radiograph or patient metadata is transmitted to third-party cloud APIs.

---

## 2. API GATEWAY SECURITY CONTROLS

### 2.1 CORS Middleware
FastAPI CORS middleware is strictly configured in `backend/app/main.py`:
- Allowed origin regex: `r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"`
- Explicit verification ensures headers are attached even on unhandled HTTP error responses.

### 2.2 Input Sanitization & Path Traversal Prevention
In `backend/app/api/v1/documentation.py`:
```python
def _resolve_safe_path(rel_path: str) -> Path:
    cleaned = rel_path.replace("\\", "/").strip("/.")
    target = (PROJECT_ROOT / cleaned).resolve()
    try:
        target.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied: path outside repository root.")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Document not found.")
    return target
```
Attempts to access files outside the repository root via `../../` patterns are blocked with HTTP 403 Forbidden.

### 2.3 Upload Content & Size Validation
- X-ray images are restricted to 25 MB max size, verifying JPEG/PNG/WebP magic bytes.
- CT archives are restricted to 150 MB max size, verifying zip/tar/gzip/dcm container structures before uncompression.
- Path traversal inside zip archives (`../` zip slips) is blocked by validating each extracted filename before disk writing.

---

## 3. CLINICAL DISCLAIMER & GOVERNANCE ENFORCEMENT

Every outbound API response payload includes a mandatory medical legal disclaimer:
> "For research and educational use only. Not a medical diagnosis. Independent verification by a qualified physician is strictly required."

The frontend renders this disclaimer permanently in the application footer and on every diagnostic result card.
