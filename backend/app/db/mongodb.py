"""
MedVision AI — Phase 8: MongoDB Async Connection & Lifecycle Manager
Location: backend/app/db/mongodb.py

Manages the application-level PyMongo AsyncMongoClient connection pool,
collection initialization, index creation, live readiness verification,
and graceful shutdown.
"""

from typing import Optional

from pymongo import AsyncMongoClient, DESCENDING
from pymongo.asynchronous.collection import AsyncCollection
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import PyMongoError

from backend.app.core.config import Settings
from backend.app.core.logging_config import get_logger
from backend.app.utils.errors import DatabaseUnavailableError

logger = get_logger("db.mongodb")


class MongoDBManager:
    """Manages singleton AsyncMongoClient pool and index lifecycle."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._client: Optional[AsyncMongoClient] = None
        self._db: Optional[AsyncDatabase] = None
        self._indexes_initialized: bool = False
        self._last_error: Optional[str] = None

    @property
    def is_client_initialized(self) -> bool:
        return self._client is not None and self._db is not None

    @property
    def indexes_initialized(self) -> bool:
        return self._indexes_initialized

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def database_name(self) -> str:
        return self._settings.mongodb_database

    @property
    def history_collection_name(self) -> str:
        return self._settings.mongodb_collection_history

    async def connect(self) -> bool:
        """
        Initialize AsyncMongoClient pool, verify connectivity via ping,
        and ensure required collection indexes exist.
        Returns True if connected and ready, False otherwise (never exposes credentials).
        """
        try:
            if self._client is None:
                self._client = AsyncMongoClient(
                    self._settings.mongodb_uri,
                    maxPoolSize=self._settings.mongodb_max_pool_size,
                    serverSelectionTimeoutMS=self._settings.mongodb_server_selection_timeout_ms,
                    connectTimeoutMS=self._settings.mongodb_server_selection_timeout_ms,
                    tz_aware=True,
                )
                self._db = self._client[self._settings.mongodb_database]

            # Verify live connectivity
            await self._client.admin.command("ping")
            await self.ensure_indexes()
            self._last_error = None
            logger.info(
                "MongoDB connected and verified (database=%s, collection=%s).",
                self._settings.mongodb_database,
                self._settings.mongodb_collection_history,
            )
            return True
        except PyMongoError as exc:
            self._last_error = f"MongoDB connection failure ({type(exc).__name__})."
            logger.error("MongoDB startup check failed: %s", type(exc).__name__)
            return False
        except Exception as exc:
            self._last_error = f"MongoDB initialization error ({type(exc).__name__})."
            logger.error("MongoDB initialization error: %s", type(exc).__name__)
            return False

    async def ensure_indexes(self) -> None:
        """Create required indexes idempotently on analysis_history and users collections."""
        collection = self.get_history_collection()
        await collection.create_index("analysis_id", unique=True, name="idx_analysis_id_unique")
        await collection.create_index([("created_at", DESCENDING)], name="idx_created_at_desc")
        await collection.create_index([("owner_id", 1), ("created_at", DESCENDING)], name="idx_owner_created_at_desc")

        users = self.get_users_collection()
        await users.create_index("user_id", unique=True, name="idx_user_id_unique")
        await users.create_index("email", unique=True, name="idx_user_email_unique")
        await users.create_index("username_lower", unique=True, name="idx_username_lower_unique")
        self._indexes_initialized = True

    async def ping(self) -> bool:
        """Execute live ping to determine true MongoDB readiness."""
        if self._client is None or self._db is None:
            self._last_error = "MongoDB client not initialized."
            return False
        try:
            await self._client.admin.command("ping")
            if not self._indexes_initialized:
                await self.ensure_indexes()
            self._last_error = None
            return True
        except PyMongoError as exc:
            self._last_error = f"MongoDB ping failed ({type(exc).__name__})."
            return False
        except Exception as exc:
            self._last_error = f"MongoDB readiness error ({type(exc).__name__})."
            return False

    def get_history_collection(self) -> AsyncCollection:
        """Return AsyncCollection handle for analysis_history or raise DatabaseUnavailableError."""
        if self._db is None:
            raise DatabaseUnavailableError("MongoDB database connection is not initialized.")
        return self._db[self._settings.mongodb_collection_history]

    def get_users_collection(self) -> AsyncCollection:
        """Return AsyncCollection handle for users collection or raise DatabaseUnavailableError."""
        if self._db is None:
            raise DatabaseUnavailableError("MongoDB database connection is not initialized.")
        return self._db[self._settings.mongodb_collection_users]

    async def close(self) -> None:
        """Gracefully close MongoDB client connection pool on shutdown."""
        if self._client is not None:
            try:
                await self._client.close()
                logger.info("MongoDB connection pool closed cleanly.")
            except Exception as exc:
                logger.warning("Error while closing MongoDB client: %s", type(exc).__name__)
            finally:
                self._client = None
                self._db = None
                self._indexes_initialized = False
