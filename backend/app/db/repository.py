"""
MedVision AI — Phase 8: Analysis History MongoDB Repository
Location: backend/app/db/repository.py

Encapsulates CRUD operations for persisted analysis metadata records.
Strictly prohibits persisting raw images, DICOM binaries, or unredacted PHI.
"""

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from pymongo import DESCENDING
from pymongo.errors import DuplicateKeyError, PyMongoError

from backend.app.core.logging_config import get_logger
from backend.app.db.mongodb import MongoDBManager
from backend.app.utils.errors import (
    DatabaseUnavailableError,
    DuplicateRecordError,
    ForbiddenAccessError,
    InvalidIdentifierError,
    RecordNotFoundError,
)

logger = get_logger("db.repository")

ANALYSIS_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")

FORBIDDEN_PERSISTENCE_KEYS = frozenset(
    {
        "raw_bytes",
        "image_bytes",
        "dicom_bytes",
        "pixel_array",
        "pixel_data",
        "overlay_image_base64",
        "base64_image",
        "patient_name",
        "patient_id",
        "patient_birth_date",
        "patient_sex",
        "patient_age",
        "patient_address",
        "other_patient_ids",
        "institution_name",
        "referring_physician_name",
        "accession_number",
        "study_instance_uid",
        "series_instance_uid",
        "sop_instance_uid",
    }
)


def _normalize_key_for_sanitization(key: Any) -> str:
    """Normalize dictionary key (lowercase, strip non-alphanumerics) for robust matching."""
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


_NORMALIZED_FORBIDDEN_KEYS = frozenset(
    _normalize_key_for_sanitization(k) for k in FORBIDDEN_PERSISTENCE_KEYS
)


def _sanitize_nested_value(value: Any) -> Any:
    """
    Recursively clone and sanitize nested dicts/lists so forbidden PHI or binary
    image keys/values never persist at any depth without mutating caller input.
    """
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in value.items():
            if _normalize_key_for_sanitization(k) in _NORMALIZED_FORBIDDEN_KEYS:
                continue
            if isinstance(v, (bytes, bytearray, memoryview)):
                continue
            cleaned[k] = _sanitize_nested_value(v)
        return cleaned

    if isinstance(value, (list, tuple)):
        return [
            _sanitize_nested_value(item)
            for item in value
            if not isinstance(item, (bytes, bytearray, memoryview))
        ]

    return value


def validate_analysis_id(analysis_id: str) -> str:
    """Validate safe analysis identifier format before database query."""
    if not isinstance(analysis_id, str) or not ANALYSIS_ID_PATTERN.match(analysis_id):
        raise InvalidIdentifierError(
            "Analysis identifier must be 8-64 alphanumeric, hyphen, or underscore characters."
        )
    return analysis_id


class AnalysisHistoryRepository:
    """MongoDB CRUD repository for MedVision AI analysis records."""

    def __init__(self, mongo_manager: MongoDBManager):
        self._mongo = mongo_manager

    @staticmethod
    def _sanitize_document_for_storage(record: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively strip forbidden image/PHI fields defensively before MongoDB insertion."""
        clean = _sanitize_nested_value(record)
        if not isinstance(clean, dict):
            clean = {}
        clean.pop("_id", None)
        if "created_at" not in clean or clean["created_at"] is None:
            clean["created_at"] = datetime.now(timezone.utc)
        return clean

    @staticmethod
    def _normalize_record_from_db(doc: Dict[str, Any]) -> Dict[str, Any]:
        """Convert MongoDB BSON types cleanly into JSON-friendly dictionaries."""
        out = dict(doc)
        if "_id" in out:
            out["record_object_id"] = str(out.pop("_id"))
        created = out.get("created_at")
        if isinstance(created, datetime):
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            out["created_at"] = created.isoformat()
        return out

    async def insert_analysis(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Persist a completed analysis record in MongoDB and return sanitized output."""
        analysis_id = validate_analysis_id(str(record.get("analysis_id", "")))
        doc_to_insert = self._sanitize_document_for_storage(record)

        try:
            collection = self._mongo.get_history_collection()
            await collection.insert_one(dict(doc_to_insert))
            logger.info("Persisted completed analysis record: analysis_id=%s", analysis_id)
            return self._normalize_record_from_db(doc_to_insert)
        except DuplicateKeyError as exc:
            logger.warning("Duplicate analysis_id rejected by MongoDB: %s", analysis_id)
            raise DuplicateRecordError(analysis_id) from exc
        except DatabaseUnavailableError:
            raise
        except PyMongoError as exc:
            logger.error("MongoDB insert error for analysis_id=%s: %s", analysis_id, type(exc).__name__)
            raise DatabaseUnavailableError(
                "Failed to persist completed analysis record to MongoDB.",
                error_code="DATABASE_PERSISTENCE_ERROR",
            ) from exc

    async def list_history(
        self,
        limit: int = 20,
        offset: int = 0,
        *,
        owner_id: Optional[str] = None,
        enforce_ownership: bool = False,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Retrieve paginated analysis records ordered newest first, scoped by owner when authenticated."""
        if limit < 1 or limit > 100:
            raise InvalidIdentifierError("Pagination 'limit' must be between 1 and 100.")
        if offset < 0:
            raise InvalidIdentifierError("Pagination 'offset' must be >= 0.")

        if enforce_ownership and not owner_id:
            return [], 0

        # When ownership is enforced or user is authenticated, strictly match non-null owner_id.
        # Legacy records with owner_id=None remain inaccessible to ordinary users pending admin review.
        query_filter: Dict[str, Any] = (
            {"owner_id": {"$eq": owner_id, "$ne": None}}
            if (enforce_ownership or owner_id is not None)
            else {}
        )

        try:
            collection = self._mongo.get_history_collection()
            total_count = await collection.count_documents(query_filter)
            cursor = (
                collection.find(query_filter, {"_id": 0})
                .sort([("created_at", DESCENDING), ("_id", DESCENDING)])
                .skip(offset)
                .limit(limit)
            )
            raw_docs = await cursor.to_list(length=limit)
            items = [self._normalize_record_from_db(doc) for doc in raw_docs]
            return items, int(total_count)
        except DatabaseUnavailableError:
            raise
        except PyMongoError as exc:
            logger.error("MongoDB history query failure: %s", type(exc).__name__)
            raise DatabaseUnavailableError(
                "Failed to retrieve analysis history from MongoDB.",
                error_code="DATABASE_QUERY_ERROR",
            ) from exc

    async def get_by_analysis_id(
        self,
        analysis_id: str,
        *,
        owner_id: Optional[str] = None,
        enforce_ownership: bool = False,
    ) -> Dict[str, Any]:
        """Retrieve single analysis record by analysis_id with strict owner isolation."""
        clean_id = validate_analysis_id(analysis_id)
        try:
            collection = self._mongo.get_history_collection()
            doc = await collection.find_one({"analysis_id": clean_id}, {"_id": 0})
            if doc is None:
                raise RecordNotFoundError(clean_id)
            doc_owner = doc.get("owner_id")
            if enforce_ownership:
                if not owner_id or doc_owner is None or doc_owner != owner_id:
                    raise ForbiddenAccessError("You do not have permission to access this analysis record.")
            elif doc_owner is not None and doc_owner != owner_id:
                raise ForbiddenAccessError("You do not have permission to access this analysis record.")
            return self._normalize_record_from_db(doc)
        except (RecordNotFoundError, ForbiddenAccessError, DatabaseUnavailableError):
            raise
        except PyMongoError as exc:
            logger.error("MongoDB get_by_analysis_id failure: %s", type(exc).__name__)
            raise DatabaseUnavailableError(
                "Failed to query analysis record from MongoDB.",
                error_code="DATABASE_QUERY_ERROR",
            ) from exc

    async def delete_by_analysis_id(
        self,
        analysis_id: str,
        *,
        owner_id: Optional[str] = None,
        enforce_ownership: bool = False,
    ) -> bool:
        """Delete single analysis record matching analysis_id after verifying ownership."""
        clean_id = validate_analysis_id(analysis_id)
        try:
            collection = self._mongo.get_history_collection()
            doc = await collection.find_one({"analysis_id": clean_id}, {"_id": 0, "owner_id": 1})
            if doc is None:
                raise RecordNotFoundError(clean_id)
            doc_owner = doc.get("owner_id")
            if enforce_ownership:
                if not owner_id or doc_owner is None or doc_owner != owner_id:
                    raise ForbiddenAccessError("You do not have permission to delete this analysis record.")
            elif doc_owner is not None and doc_owner != owner_id:
                raise ForbiddenAccessError("You do not have permission to delete this analysis record.")

            result = await collection.delete_one({"analysis_id": clean_id})
            if result.deleted_count == 0:
                raise RecordNotFoundError(clean_id)
            logger.info("Deleted analysis record from MongoDB: analysis_id=%s", clean_id)
            return True
        except (RecordNotFoundError, ForbiddenAccessError, DatabaseUnavailableError):
            raise
        except PyMongoError as exc:
            logger.error("MongoDB delete_by_analysis_id failure: %s", type(exc).__name__)
            raise DatabaseUnavailableError(
                "Failed to delete analysis record from MongoDB.",
                error_code="DATABASE_DELETE_ERROR",
            ) from exc
