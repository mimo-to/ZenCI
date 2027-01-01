import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

_MIN_PGVECTOR_VERSION = (0, 8, 7)
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)")
_REQUIRED_TRGM_COLUMNS = frozenset({"symbol_name", "file_path"})

_MIGRATION_STATEMENTS = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    "CREATE EXTENSION IF NOT EXISTS pg_trgm",
    """
    CREATE TABLE IF NOT EXISTS code_chunks (
        chunk_id UUID PRIMARY KEY,
        repo_full_name TEXT NOT NULL,
        commit_sha TEXT NOT NULL,
        file_path TEXT NOT NULL,
        start_line INTEGER NOT NULL CHECK (start_line >= 1),
        end_line INTEGER NOT NULL CHECK (end_line >= start_line),
        symbol_name TEXT NOT NULL,
        chunk_kind TEXT NOT NULL CHECK (
            chunk_kind IN ('function', 'async_function', 'class', 'method', 'module_window')
        ),
        imports_header TEXT NOT NULL DEFAULT '',
        enclosing_class TEXT,
        content TEXT NOT NULL,
        identifier_text TEXT NOT NULL,
        identifier_tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', identifier_text)) STORED,
        embedding vector(1536) NOT NULL,
        UNIQUE (repo_full_name, commit_sha, file_path, start_line, end_line)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_code_chunks_embedding_hnsw "
    "ON code_chunks USING hnsw (embedding vector_cosine_ops)",
    "CREATE INDEX IF NOT EXISTS idx_code_chunks_identifier_tsv_gin "
    "ON code_chunks USING gin (identifier_tsv)",
    "CREATE INDEX IF NOT EXISTS idx_code_chunks_symbol_trgm_gin "
    "ON code_chunks USING gin (symbol_name gin_trgm_ops)",
    "CREATE INDEX IF NOT EXISTS idx_code_chunks_file_path_trgm_gin "
    "ON code_chunks USING gin (file_path gin_trgm_ops)",
    "CREATE INDEX IF NOT EXISTS idx_code_chunks_repo_commit "
    "ON code_chunks (repo_full_name, commit_sha)",
    """
    CREATE TABLE IF NOT EXISTS jobs (
        thread_id UUID PRIMARY KEY,
        idempotency_key TEXT UNIQUE NOT NULL,
        repo_full_name TEXT NOT NULL,
        head_sha TEXT NOT NULL,
        base_branch TEXT NOT NULL,
        workflow_run_id BIGINT NOT NULL,
        delivery_id TEXT,
        status TEXT NOT NULL CHECK (
            status IN ('queued', 'running', 'paused_hitl', 'completed', 'abstained', 'failed')
        ),
        branch_name TEXT,
        draft_pr_url TEXT,
        draft_pr_number INTEGER,
        terminal_reason TEXT,
        error_message TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        started_at TIMESTAMPTZ,
        completed_at TIMESTAMPTZ
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_jobs_status_created_at ON jobs (status, created_at)",
    """
    CREATE TABLE IF NOT EXISTS run_audit_logs (
        audit_id BIGSERIAL PRIMARY KEY,
        thread_id UUID NOT NULL REFERENCES jobs(thread_id) ON DELETE RESTRICT,
        event_type TEXT NOT NULL CHECK (
            event_type IN (
                'SECURITY_VIOLATION',
                'INJECTION_ALERT',
                'HITL_DECISION',
                'BUDGET_EXCEEDED',
                'PR_OPENED'
            )
        ),
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        trace_url TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_run_audit_logs_thread_created "
    "ON run_audit_logs (thread_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_run_audit_logs_event_type ON run_audit_logs (event_type)",
)


@dataclass(frozen=True, slots=True)
class DbHealth:
    pgvector_version: str
    pg_trgm_installed: bool
    embedding_type: str
    trgm_index_columns: tuple[str, ...]


def create_pool(
    database_url: str, *, min_size: int = 1, max_size: int = 4
) -> AsyncConnectionPool[Any]:
    return AsyncConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs={"autocommit": True, "row_factory": dict_row},
    )


def format_vector(values: Sequence[float], expected_dim: int = 1536) -> str:
    if isinstance(values, (str, bytes, bytearray, memoryview)):
        raise ValueError("embedding must be a sequence of finite floats")
    if len(values) != expected_dim:
        raise ValueError(f"expected embedding dimension {expected_dim}, got {len(values)}")
    parts: list[str] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("embedding elements must be finite numbers, not bool")
        try:
            value = float(item)
        except OverflowError as exc:
            raise ValueError("embedding elements must be finite (no overflow)") from exc
        if not math.isfinite(value):
            raise ValueError("embedding elements must be finite (no NaN or Inf)")
        parts.append(repr(value))
    return f"[{','.join(parts)}]"


async def migrate(pool: AsyncConnectionPool[Any]) -> None:
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            for statement in _MIGRATION_STATEMENTS:
                await cur.execute(statement)


def _parse_version_tuple(raw: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(raw)
    if match is None:
        raise RuntimeError(f"unable to parse pgvector extension version: {raw!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


async def verify_db_ready(pool: AsyncConnectionPool[Any]) -> DbHealth:
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT extname, extversion FROM pg_extension "
                "WHERE extname IN ('vector', 'pg_trgm')"
            )
            extensions = {row["extname"]: row["extversion"] for row in await cur.fetchall()}

            vector_version = extensions.get("vector")
            if vector_version is None:
                raise RuntimeError("pgvector extension ('vector') is not installed")
            if _parse_version_tuple(vector_version) < _MIN_PGVECTOR_VERSION:
                raise RuntimeError(
                    f"pgvector version {vector_version!r} is older than required >= 0.8.7"
                )
            if "pg_trgm" not in extensions:
                raise RuntimeError("pg_trgm extension is not installed")

            await cur.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod) AS embedding_type
                FROM pg_class c
                JOIN pg_attribute a ON a.attrelid = c.oid
                WHERE c.oid = to_regclass('code_chunks')
                  AND a.attname = 'embedding'
                  AND NOT a.attisdropped
                """
            )
            emb_row = await cur.fetchone()
            embedding_type = emb_row["embedding_type"] if emb_row is not None else None
            if embedding_type != "vector(1536)":
                raise RuntimeError(
                    f"code_chunks.embedding type must be vector(1536), got {embedding_type!r}"
                )

            await cur.execute(
                """
                SELECT DISTINCT i.indexrelid, a.attname AS column_name
                FROM pg_index i
                JOIN pg_class idx ON idx.oid = i.indexrelid
                JOIN pg_am am ON am.oid = idx.relam
                JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]
                JOIN pg_opclass opc ON opc.oid = i.indclass[0]
                WHERE i.indrelid = to_regclass('code_chunks')
                  AND i.indisvalid
                  AND i.indisready
                  AND i.indnatts = 1
                  AND i.indnkeyatts = 1
                  AND i.indexprs IS NULL
                  AND i.indpred IS NULL
                  AND am.amname = 'gin'
                  AND opc.opcname = 'gin_trgm_ops'
                  AND a.attname IN ('symbol_name', 'file_path')
                """
            )
            rows = await cur.fetchall()

            await cur.execute("SELECT to_regclass('jobs') AS jobs_table")
            jobs_row = await cur.fetchone()
            if jobs_row is None or jobs_row["jobs_table"] is None:
                raise RuntimeError("required table 'jobs' does not exist")

            await cur.execute("SELECT to_regclass('run_audit_logs') AS audit_table")
            audit_row = await cur.fetchone()
            if audit_row is None or audit_row["audit_table"] is None:
                raise RuntimeError("required table 'run_audit_logs' does not exist")

    col_to_index_oids: dict[str, set[int]] = {}
    for row in rows:
        col_to_index_oids.setdefault(row["column_name"], set()).add(row["indexrelid"])

    if not _REQUIRED_TRGM_COLUMNS.issubset(col_to_index_oids):
        missing = sorted(_REQUIRED_TRGM_COLUMNS - col_to_index_oids.keys())
        raise RuntimeError(f"missing gin_trgm_ops index on code_chunks columns: {missing}")

    sym_oids = col_to_index_oids["symbol_name"]
    path_oids = col_to_index_oids["file_path"]
    if not any(s_oid != p_oid for s_oid in sym_oids for p_oid in path_oids):
        raise RuntimeError(
            "code_chunks requires two separate single-column gin_trgm_ops indexes "
            "on symbol_name and file_path"
        )

    return DbHealth(
        pgvector_version=vector_version,
        pg_trgm_installed=True,
        embedding_type=embedding_type,
        trgm_index_columns=tuple(sorted(_REQUIRED_TRGM_COLUMNS)),
    )
