"""Database manager with LangGraph integration"""

import structlog
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from aegra_api.config import load_store_config
from aegra_api.settings import settings

logger = structlog.get_logger(__name__)

# Session-level PostgreSQL advisory lock key for out-of-band LangGraph schema setup.
# ASCII "AEGRALG" plus 0x01; held on the dedicated connection until it closes.
_LANGGRAPH_SETUP_LOCK_KEY = 0x41454752414C4701


async def _setup_schema(checkpointer: AsyncPostgresSaver, store: AsyncPostgresStore) -> None:
    await checkpointer.setup()
    await store.setup()


async def upgrade_langgraph_schema() -> None:
    """Apply LangGraph migrations from the CLI without opening the application pools.

    Uses a session-level advisory lock, so run upgrades over a direct or
    session-pooled PostgreSQL connection rather than a transaction-pooling proxy.
    """
    store_config = load_store_config()
    index = store_config.get("index") if store_config else None
    async with await AsyncConnection.connect(
        settings.db.database_url_sync, autocommit=True, prepare_threshold=None, row_factory=dict_row
    ) as conn:
        # Serialize concurrent upgrade jobs, such as per-replica init containers.
        # The lock stays on this connection until it closes; LangGraph's migrations
        # include CREATE INDEX CONCURRENTLY, so setup cannot run inside a transaction.
        await conn.execute("SELECT pg_advisory_lock(%s)", (_LANGGRAPH_SETUP_LOCK_KEY,))
        await _setup_schema(AsyncPostgresSaver(conn=conn), AsyncPostgresStore(conn=conn, index=index))


class DatabaseManager:
    """Manages database connections and LangGraph persistence components"""

    def __init__(self) -> None:
        self.engine: AsyncEngine | None = None

        # Shared pool for LangGraph components (Checkpointer + Store)
        self.lg_pool: AsyncConnectionPool | None = None
        self._checkpointer: AsyncPostgresSaver | None = None
        self._store: AsyncPostgresStore | None = None
        self._database_url = settings.db.database_url

    async def initialize(self) -> None:
        """Initialize database connections and LangGraph components"""
        # Idempotency check: if already initialized, do nothing
        if self.engine:
            return

        try:
            await self._initialize_components()
        except BaseException:
            # BaseException so a cancelled startup also releases its pools before propagating.
            await self._release_after_failed_init()
            raise

    async def _release_after_failed_init(self) -> None:
        """Close whatever a failed initialize() opened, without masking the original error."""
        try:
            await self.close()
        except Exception:
            logger.exception("Cleanup after failed database initialization also failed")

    async def _initialize_components(self) -> None:
        # 1. SQLAlchemy Engine (app metadata, uses asyncpg)
        # We strictly limit this pool because the main load
        # is handled by LangGraph components.
        self.engine = create_async_engine(
            self._database_url,
            pool_size=settings.pool.SQLALCHEMY_POOL_SIZE,
            max_overflow=settings.pool.SQLALCHEMY_MAX_OVERFLOW,
            pool_pre_ping=True,
            echo=settings.db.DB_ECHO_LOG,
            connect_args={"prepared_statement_cache_size": 0},  # PgBouncer compatibility
        )

        lg_max = settings.pool.LANGGRAPH_MAX_POOL_SIZE
        lg_kwargs = {
            "autocommit": True,
            "prepare_threshold": None,  # Disable prepared statements for PgBouncer compatibility
            "row_factory": dict_row,  # LangGraph requires dictionary rows, not tuples
        }

        # Create a single shared pool.
        # 'open=False' is important to avoid RuntimeWarning; we open it explicitly below.
        self.lg_pool = AsyncConnectionPool(
            conninfo=settings.db.database_url_sync,
            min_size=settings.pool.LANGGRAPH_MIN_POOL_SIZE,
            max_size=lg_max,
            open=False,
            kwargs=lg_kwargs,
            check=AsyncConnectionPool.check_connection,
        )

        # Explicitly open the pool
        await self.lg_pool.open()

        # 2. Initialize LangGraph components using the shared pool
        # Passing 'conn=self.lg_pool' prevents components from creating their own pools.

        logger.info(f"Initializing LangGraph components with shared pool (max {lg_max} conns)...")

        self._checkpointer = AsyncPostgresSaver(conn=self.lg_pool)

        # Load store configuration for semantic search (if configured)
        store_config = load_store_config()
        index_config = store_config.get("index") if store_config else None

        self._store = AsyncPostgresStore(conn=self.lg_pool, index=index_config)
        if settings.app.RUN_MIGRATIONS_ON_STARTUP:
            await _setup_schema(self._checkpointer, self._store)

        if index_config:
            embed_model = index_config.get("embed", "unknown")
            logger.info(f"Semantic store enabled with embeddings: {embed_model}")

        logger.info("✅ Database and LangGraph components initialized")

    async def close(self) -> None:
        """Close database connections"""
        engine, pool = self.engine, self.lg_pool
        # Cleared up front so a failed close cannot leave initialize() short-circuiting on a stale engine.
        self.engine = None
        self.lg_pool = None
        self._checkpointer = None
        self._store = None

        try:
            if engine:
                await engine.dispose()
        finally:
            if pool:
                await pool.close()

        logger.info("✅ Database connections closed")

    def get_checkpointer(self) -> AsyncPostgresSaver:
        """Return the live AsyncPostgresSaver instance."""
        if self._checkpointer is None:
            raise RuntimeError("Database not initialized")
        return self._checkpointer

    def get_store(self) -> AsyncPostgresStore:
        """Return the live AsyncPostgresStore instance."""
        if self._store is None:
            raise RuntimeError("Database not initialized")
        return self._store

    def get_engine(self) -> AsyncEngine:
        """Get the SQLAlchemy engine for metadata tables"""
        if not self.engine:
            raise RuntimeError("Database not initialized")
        return self.engine


# Global database manager instance
db_manager = DatabaseManager()
