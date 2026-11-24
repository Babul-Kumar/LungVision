"""
Encrypted SQLite audit & examination persistence store.

Provides:
- Encryption at rest via Fernet authenticated symmetric encryption for sensitive examination payloads.
- Examination-scoped idempotency key lookup preventing duplicate retries from diverging or cross-contaminating.
- Access audit logging and configurable data retention / deletion support.
"""

import base64
import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from cryptography.fernet import Fernet

from backend.app.config import settings
from backend.app.core.errors import ResourceNotFoundError


def _derive_fernet() -> Fernet:
    if settings.HYBRID_AUDIT_ENCRYPTION_KEY:
        raw_key = settings.HYBRID_AUDIT_ENCRYPTION_KEY.encode("utf-8")
        return Fernet(raw_key)
    digest = hashlib.sha256(
        f"{settings.HYBRID_AUTH_SECRET}:lungvision-audit-at-rest-v1".encode("utf-8")
    ).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


class HybridAuditStore:
    """Thread-safe encrypted persistence layer for hybrid examinations and access trails."""

    def __init__(self, db_path: Optional[Path] = None):
        self._db_path = Path(db_path or settings.HYBRID_AUDIT_DB_PATH)
        self._lock = threading.Lock()
        self._fernet = _derive_fernet()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        if self._initialized:
            return
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hybrid_examinations (
                examination_id TEXT PRIMARY KEY,
                owner_user_id TEXT NOT NULL,
                patient_ref_hash TEXT,
                idempotency_key TEXT,
                image_sha256 TEXT NOT NULL,
                lifecycle_state TEXT NOT NULL,
                execution_status TEXT NOT NULL,
                comparison_status TEXT NOT NULL,
                review_status TEXT NOT NULL,
                reviewer_id TEXT,
                review_notes TEXT,
                encrypted_payload BLOB NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                retention_expires_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_hybrid_idempotency ON hybrid_examinations (idempotency_key, owner_user_id)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_access_log (
                event_id TEXT PRIMARY KEY,
                examination_id TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                action TEXT NOT NULL,
                outcome TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.commit()
        self._initialized = True

    def _encrypt_json(self, data: Dict[str, Any]) -> bytes:
        serialized = json.dumps(data, separators=(",", ":"), default=str).encode("utf-8")
        return self._fernet.encrypt(serialized)

    def _decrypt_json(self, token: bytes) -> Dict[str, Any]:
        plaintext = self._fernet.decrypt(token)
        return json.loads(plaintext.decode("utf-8"))

    def save_examination(
        self,
        *,
        examination_id: str,
        owner_user_id: str,
        patient_ref_hash: Optional[str],
        idempotency_key: Optional[str],
        image_sha256: str,
        lifecycle_state: str,
        execution_status: str,
        comparison_status: str,
        review_status: str,
        payload: Dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=max(1, int(settings.HYBRID_AUDIT_RETENTION_DAYS)))
        enc = self._encrypt_json(payload)

        with self._lock, self._connect() as conn:
            self._ensure_schema(conn)
            conn.execute(
                """
                INSERT INTO hybrid_examinations (
                    examination_id, owner_user_id, patient_ref_hash, idempotency_key,
                    image_sha256, lifecycle_state, execution_status, comparison_status,
                    review_status, reviewer_id, review_notes, encrypted_payload,
                    created_at, updated_at, retention_expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?)
                ON CONFLICT(examination_id) DO UPDATE SET
                    lifecycle_state=excluded.lifecycle_state,
                    execution_status=excluded.execution_status,
                    comparison_status=excluded.comparison_status,
                    review_status=excluded.review_status,
                    encrypted_payload=excluded.encrypted_payload,
                    updated_at=excluded.updated_at
                """,
                (
                    examination_id,
                    owner_user_id,
                    patient_ref_hash,
                    idempotency_key,
                    image_sha256,
                    lifecycle_state,
                    execution_status,
                    comparison_status,
                    review_status,
                    enc,
                    now.isoformat(),
                    now.isoformat(),
                    expires.isoformat(),
                ),
            )
            conn.commit()

    def get_by_idempotency_key(
        self,
        idempotency_key: str,
        owner_user_id: str,
    ) -> Optional[Dict[str, Any]]:
        if not idempotency_key:
            return None
        with self._lock, self._connect() as conn:
            self._ensure_schema(conn)
            row = conn.execute(
                """
                SELECT * FROM hybrid_examinations
                WHERE idempotency_key = ? AND owner_user_id = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (idempotency_key, owner_user_id),
            ).fetchone()
            if not row:
                return None
            return self._row_to_record(row)

    def get_examination(self, examination_id: str) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            self._ensure_schema(conn)
            row = conn.execute(
                "SELECT * FROM hybrid_examinations WHERE examination_id = ?",
                (examination_id,),
            ).fetchone()
            if not row:
                raise ResourceNotFoundError("Examination", examination_id)
            return self._row_to_record(row)

    def _row_to_record(self, row: sqlite3.Row) -> Dict[str, Any]:
        payload = self._decrypt_json(row["encrypted_payload"])
        return {
            "examination_id": row["examination_id"],
            "owner_user_id": row["owner_user_id"],
            "patient_ref_hash": row["patient_ref_hash"],
            "idempotency_key": row["idempotency_key"],
            "image_sha256": row["image_sha256"],
            "lifecycle_state": row["lifecycle_state"],
            "execution_status": row["execution_status"],
            "comparison_status": row["comparison_status"],
            "review_status": row["review_status"],
            "reviewer_id": row["reviewer_id"],
            "review_notes": row["review_notes"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "retention_expires_at": row["retention_expires_at"],
            "payload": payload,
        }

    def mark_review_completed(
        self,
        examination_id: str,
        reviewer_id: str,
        review_notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        rec = self.get_examination(examination_id)
        now = datetime.now(timezone.utc).isoformat()
        payload = dict(rec["payload"])
        if isinstance(payload.get("hybrid_evidence"), dict):
            payload["hybrid_evidence"]["review_status"] = "REVIEW_COMPLETED"
            for comp in (payload["hybrid_evidence"].get("comparisons") or {}).values():
                if isinstance(comp, dict):
                    comp["review_status"] = "COMPLETED"
        payload["review_status"] = "REVIEW_COMPLETED"
        enc = self._encrypt_json(payload)

        with self._lock, self._connect() as conn:
            self._ensure_schema(conn)
            conn.execute(
                """
                UPDATE hybrid_examinations
                SET review_status = 'REVIEW_COMPLETED',
                    reviewer_id = ?,
                    review_notes = ?,
                    encrypted_payload = ?,
                    updated_at = ?
                WHERE examination_id = ?
                """,
                (reviewer_id, review_notes or "", enc, now, examination_id),
            )
            conn.commit()
        return self.get_examination(examination_id)

    def delete_examination(self, examination_id: str) -> bool:
        with self._lock, self._connect() as conn:
            self._ensure_schema(conn)
            cur = conn.execute(
                "DELETE FROM hybrid_examinations WHERE examination_id = ?",
                (examination_id,),
            )
            conn.commit()
            return cur.rowcount > 0

    def purge_expired_records(self) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            self._ensure_schema(conn)
            cur = conn.execute(
                "DELETE FROM hybrid_examinations WHERE retention_expires_at <= ?",
                (now,),
            )
            conn.commit()
            return cur.rowcount

    def log_access_event(
        self,
        *,
        examination_id: str,
        actor_id: str,
        actor_role: str,
        action: str,
        outcome: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            self._ensure_schema(conn)
            conn.execute(
                """
                INSERT INTO audit_access_log (
                    event_id, examination_id, actor_id, actor_role, action, outcome, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"evt_{uuid.uuid4().hex[:12]}",
                    examination_id,
                    actor_id,
                    actor_role,
                    action,
                    outcome,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()

    def get_access_events(self, examination_id: str) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            self._ensure_schema(conn)
            rows = conn.execute(
                """
                SELECT event_id, examination_id, actor_id, actor_role, action, outcome, timestamp
                FROM audit_access_log WHERE examination_id = ? ORDER BY timestamp ASC
                """,
                (examination_id,),
            ).fetchall()
            return [dict(r) for r in rows]


hybrid_audit_store = HybridAuditStore()
