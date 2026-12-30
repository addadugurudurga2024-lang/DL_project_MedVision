"""
MedVision AI — Bounded Server-Side Temporary Analysis Result Store
Location: backend/app/services/temp_result_store.py

Retains sanitized analysis metadata temporarily in memory with strict bounds and TTL
until the user explicitly saves the result to MongoDB via POST /api/v1/history/save.
Strictly excludes raw images, pixel arrays, DICOM headers, and patient PHI.
"""

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hmac
import secrets
import threading
from typing import Any, Dict, Optional, Tuple

from backend.app.core.config import Settings
from backend.app.db.repository import AnalysisHistoryRepository
from backend.app.utils.errors import (
    ForbiddenAccessError,
    InvalidSaveTokenError,
    ResultExpiredOrNotFoundError,
)


@dataclass
class TemporaryResultEntry:
    result_id: str
    save_token: str
    sanitized_record: Dict[str, Any]
    created_at: datetime
    expires_at: datetime
    owner_id: Optional[str] = None
    persisted_analysis_id: Optional[str] = None
    persisted_record: Optional[Dict[str, Any]] = None
    save_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class TemporaryResultStore:
    """Thread-safe, bounded TTL cache for unsaved analysis metadata."""

    def __init__(self, settings: Settings):
        self._ttl_seconds = max(30, int(settings.temp_result_ttl_seconds))
        self._max_entries = max(5, int(settings.temp_result_max_entries))
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, TemporaryResultEntry]" = OrderedDict()

    def _purge_expired_locked(self, now: datetime) -> None:
        expired_keys = [
            key
            for key, entry in self._entries.items()
            if entry.expires_at <= now
        ]
        for key in expired_keys:
            del self._entries[key]

    def put_temporary_result(
        self,
        result_id: str,
        sanitized_record: Dict[str, Any],
        owner_id: Optional[str] = None,
    ) -> Tuple[str, datetime]:
        """Store sanitized metadata with a cryptographic save token and return (save_token, expires_at)."""
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=self._ttl_seconds)
        save_token = secrets.token_urlsafe(32)
        clean_record = AnalysisHistoryRepository._sanitize_document_for_storage(sanitized_record)

        entry = TemporaryResultEntry(
            result_id=result_id,
            save_token=save_token,
            sanitized_record=clean_record,
            created_at=now,
            expires_at=expires_at,
            owner_id=owner_id,
        )

        with self._lock:
            self._purge_expired_locked(now)
            while len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)
            self._entries[result_id] = entry

        return save_token, expires_at

    def get_verified_entry(
        self,
        result_id: str,
        save_token: str,
        *,
        owner_id: Optional[str] = None,
        enforce_ownership: bool = False,
    ) -> TemporaryResultEntry:
        """Verify existence, non-expiration, constant-time token match, and owner match."""
        now = datetime.now(timezone.utc)
        with self._lock:
            self._purge_expired_locked(now)
            entry = self._entries.get(result_id)
            if entry is None:
                raise ResultExpiredOrNotFoundError(result_id)

            if not hmac.compare_digest(entry.save_token, save_token or ""):
                raise InvalidSaveTokenError()

            if (enforce_ownership or entry.owner_id is not None) and entry.owner_id != owner_id:
                raise ForbiddenAccessError("You do not have permission to save this temporary analysis result.")

            # Refresh LRU position
            self._entries.move_to_end(result_id)
            return entry

    def mark_persisted(
        self,
        result_id: str,
        persisted_analysis_id: str,
        persisted_record: Dict[str, Any],
    ) -> None:
        """Record successful MongoDB persistence on the temporary entry for idempotency."""
        with self._lock:
            entry = self._entries.get(result_id)
            if entry is not None:
                entry.persisted_analysis_id = persisted_analysis_id
                entry.persisted_record = dict(persisted_record)

    def clear(self) -> None:
        """Release all temporary cached records cleanly (e.g., on shutdown)."""
        with self._lock:
            self._entries.clear()

    def count(self) -> int:
        now = datetime.now(timezone.utc)
        with self._lock:
            self._purge_expired_locked(now)
            return len(self._entries)
