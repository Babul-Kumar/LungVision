# LungVision AI — Hybrid Clinical AI Security, Privacy & Data Governance

**Document Version:** 1.0  
**Scope:** Backend credential isolation, workstation authentication/authorization, encryption at rest, PHI minimization, DICOM metadata handling, audit trails, and data retention.

---

## 1. Non-Compliance Claim Notice (Governance Honesty)

Implementing technical controls such as authentication, TLS configuration enforcement, encryption at rest, and audit logging **does not constitute HIPAA, India DPDP Act, GDPR, FDA, or CDSCO compliance certification**. Formal legal review, organizational Business Associate Agreements (BAAs) / Data Processing Agreements (DPAs), clinical risk assessment, and regulatory clearance are mandatory prior to clinical use with patient data.

---

## 2. Backend-Only Secrets & Credential Isolation

- **Zero Frontend Secret Exposure:** All external clinical AI provider settings (`CLINICAL_AI_ENABLED`, `CLINICAL_AI_PROVIDER`, `CLINICAL_AI_APPROVED`, `CLINICAL_AI_API_URL`, `CLINICAL_AI_API_KEY`, `HYBRID_AUTH_SECRET`, `HYBRID_PHI_HMAC_SALT`, `HYBRID_AUDIT_ENCRYPTION_KEY`) live exclusively in `backend/app/config.py` / `backend/.env` (never under `VITE_*` variables).
- **Sanitized Metadata API:** `GET /api/v1/hybrid/providers` returns only non-secret capability descriptors and policy status.
- **TLS Enforcement:** `ApprovedEnterpriseClinicalProvider._validate_readiness()` rejects non-HTTPS upstream URLs for remote endpoints (`ProviderPolicyViolationError`).

---

## 3. Authentication, Role Authorization & Examination Isolation

Implemented in `backend/app/core/auth.py` and `backend/app/api/v1/auth.py` + `hybrid.py`:

- **Signed Bearer Tokens:** Short-lived HMAC-SHA256 JWT tokens (`POST /api/v1/auth/session`, validated via `PyJWT`) identify `user_id`, `role` (`patient`, `clinician`, `researcher`, `admin`), and expiration (`exp`). Missing or tampered tokens fail closed with HTTP `401 AUTH_REQUIRED`.
- **Role-Based Access Control (RBAC):**
  - `patient` role may create and inspect only their own examinations (`verify_examination_access()` fails closed with HTTP `403 FORBIDDEN` when requesting another user's `examination_id`).
  - `patient` role is blocked (`403`) from invoking simulated mock sandbox flags (`use_mock_sandbox=True`) and from completing clinician review sign-offs (`POST /api/v1/hybrid/examinations/{id}/review`).
  - `clinician`, `researcher`, and `admin` roles may inspect clinical station examinations and record `REVIEW_COMPLETED` sign-offs.

---

## 4. PHI Minimization, EXIF / DICOM Handling & Encryption at Rest

- **One-Way Identifier Hashing:** Optional patient identifiers passed at upload are immediately transformed using keyed HMAC-SHA256 (`minimize_patient_identifier()` -> `pid_<24-hex>`) using `HYBRID_PHI_HMAC_SALT`. Raw names or medical record numbers are neither persisted in `hybrid_audit.db` nor forwarded to external providers.
- **Metadata Stripping:** `_extract_image_provenance_and_sanitized_bytes()` reads dimensions, format, and EXIF orientation (`tag 274`) for local provenance, then re-encodes stripped pixel bytes (`exif_tags_stripped: true`, `conversion_metadata.windowing_altered: false`) prior to any approved external transfer.
- **DICOM PHI Policy:** Direct `.dcm` transfer to unapproved external APIs is prohibited. When DICOM metadata normalization is used in downstream clinical gateways, identifying tags (`PatientName`, `PatientID`, `PatientBirthDate`, `InstitutionName`) must be de-identified prior to external dispatch and full DICOM window/level conversion metadata preserved.
- **Encryption at Rest:** `HybridAuditStore` (`backend/app/services/audit_store.py`) encrypts serialized examination payloads in SQLite (`hybrid_examinations.encrypted_payload`) using authenticated symmetric `Fernet` encryption derived from `HYBRID_AUDIT_ENCRYPTION_KEY` / `HYBRID_AUTH_SECRET`.

---

## 5. Access Auditing, Retention & Deletion

- **Access Audit Table (`audit_access_log`):** Every examination creation, idempotent replay, read attempt (`ALLOWED` or `DENIED`), clinician review completion, cancellation, and deletion logs `actor_id`, `actor_role`, `action`, `outcome`, and UTC timestamp.
- **Retention & Right to Erasure:** Records store an automatic `retention_expires_at` timestamp (`HYBRID_AUDIT_RETENTION_DAYS`, default `30` days), support scheduled cleanup via `hybrid_audit_store.purge_expired_records()`, and support immediate authorized deletion via `DELETE /api/v1/hybrid/examinations/{examination_id}`.
