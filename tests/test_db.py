import asyncio
import math
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psycopg.errors
import pytest

from zenci.db import create_pool, format_vector, migrate, verify_db_ready


class _FakeCursor:
    def __init__(
        self,
        responses: dict[str, list[dict[str, Any]]],
        executed: list[str],
    ) -> None:
        self._responses = responses
        self._executed = executed
        self._rows: list[dict[str, Any]] = []

    async def execute(self, query: str, params: Any = None) -> None:
        del params
        self._executed.append(query)
        for marker, rows in self._responses.items():
            if marker in query:
                self._rows = list(rows)
                return
        raise AssertionError(f"Unexpected SQL in fake cursor: {query}")

    async def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeConnection:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor

    @asynccontextmanager
    async def cursor(self) -> Any:
        yield self._cursor


class _FakePool:
    def __init__(self, responses: dict[str, list[dict[str, Any]]]) -> None:
        self.executed: list[str] = []
        self._cursor = _FakeCursor(responses, self.executed)

    @asynccontextmanager
    async def connection(self) -> Any:
        yield _FakeConnection(self._cursor)


def _valid_health_responses(
    *,
    vector_version: str = "1.0.0",
    include_pg_trgm: bool = True,
    embedding_type: str = "vector(1536)",
    trgm_rows: list[dict[str, Any]] | None = None,
    jobs_table: str | None = "jobs",
    audit_table: str | None = "run_audit_logs",
) -> dict[str, list[dict[str, Any]]]:
    exts = [{"extname": "vector", "extversion": vector_version}]
    if include_pg_trgm:
        exts.append({"extname": "pg_trgm", "extversion": "1.6"})
    return {
        "pg_extension": exts,
        "format_type": [{"embedding_type": embedding_type}] if embedding_type else [],
        "pg_index": (
            [
                {"indexrelid": 101, "column_name": "symbol_name"},
                {"indexrelid": 102, "column_name": "file_path"},
            ]
            if trgm_rows is None
            else trgm_rows
        ),
        "to_regclass('jobs')": [{"jobs_table": jobs_table}],
        "to_regclass('run_audit_logs')": [{"audit_table": audit_table}],
    }


def test_format_vector_accepts_exact_dim_and_rejects_invalid_inputs() -> None:
    literal = format_vector([0.0, 1, -0.5] + [0.0] * 1533)
    assert literal.startswith("[0.0,1.0,-0.5,")
    assert literal.endswith("]")
    assert " " not in literal

    for bad_values in (
        [0.0] * 1535,
        [0.0] * 1537,
        [True] + [0.0] * 1535,
        [False] + [0.0] * 1535,
        [math.nan] + [0.0] * 1535,
        [math.inf] + [0.0] * 1535,
        [-math.inf] + [0.0] * 1535,
        ["0.1"] + [0.0] * 1535,  # type: ignore[list-item]
        [10**400] + [0.0] * 1535,
        b"x" * 1536,  # type: ignore[arg-type]
        bytearray(1536),  # type: ignore[arg-type]
        "x" * 1536,  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            format_vector(bad_values)


def test_create_pool_is_closed_and_sets_autocommit_dict_row() -> None:
    pool = create_pool("postgresql://user:pass@127.0.0.1:5432/zenci", min_size=1, max_size=3)
    assert pool.closed is True
    assert pool.min_size == 1
    assert pool.max_size == 3
    assert pool.kwargs["autocommit"] is True
    assert pool.kwargs["row_factory"].__name__ == "dict_row"


def test_init_sql_enables_vector_and_pg_trgm() -> None:
    sql_path = Path(__file__).resolve().parents[1] / "docker/init/01-vector.sql"
    content = sql_path.read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in content
    assert "CREATE EXTENSION IF NOT EXISTS pg_trgm;" in content


def test_verify_db_ready_catalog_checks_and_read_only_guarantee() -> None:
    async def _run() -> None:
        pool = _FakePool(_valid_health_responses(vector_version="0.8.7-rc1"))
        health = await verify_db_ready(pool)  # type: ignore[arg-type]
        assert health.pgvector_version == "0.8.7-rc1"
        assert health.pg_trgm_installed is True
        assert health.embedding_type == "vector(1536)"
        assert health.trgm_index_columns == ("file_path", "symbol_name")
        for sql in pool.executed:
            upper = sql.upper()
            for forbidden in ("CREATE ", "ALTER ", "DROP ", "INSERT ", "UPDATE ", "DELETE "):
                assert forbidden not in upper

        minor_10 = _FakePool(_valid_health_responses(vector_version="0.10.0"))
        assert (await verify_db_ready(minor_10)).pgvector_version == "0.10.0"  # type: ignore[arg-type]

        cases = [
            _valid_health_responses(vector_version="0.8.6"),
            _valid_health_responses(vector_version="invalid"),
            _valid_health_responses(include_pg_trgm=False),
            _valid_health_responses(embedding_type=""),
            _valid_health_responses(embedding_type="vector(768)"),
            _valid_health_responses(trgm_rows=[{"indexrelid": 101, "column_name": "symbol_name"}]),
            _valid_health_responses(
                trgm_rows=[
                    {"indexrelid": 101, "column_name": "symbol_name"},
                    {"indexrelid": 101, "column_name": "file_path"},
                ]
            ),
            _valid_health_responses(jobs_table=None),
            _valid_health_responses(audit_table=None),
        ]
        for responses in cases:
            bad_pool = _FakePool(responses)
            with pytest.raises(RuntimeError):
                await verify_db_ready(bad_pool)  # type: ignore[arg-type]

    asyncio.run(_run())


@pytest.mark.postgres
def test_postgres_migrate_idempotent_verify_and_index_plans() -> None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL not set")

    async def _run() -> None:
        pool = create_pool(database_url, min_size=1, max_size=2)
        await pool.open()
        repo = f"test/s1-{uuid.uuid4().hex[:8]}"
        sha = "deadbeef"
        job_tid = uuid.uuid4()
        inserted = False
        job_inserted = False
        try:
            await migrate(pool)
            await migrate(pool)
            health = await verify_db_ready(pool)
            assert health.embedding_type == "vector(1536)"
            assert health.trgm_index_columns == ("file_path", "symbol_name")

            vec = format_vector([0.001] * 1536)
            async with pool.connection() as conn:
                async with conn.cursor() as cur:
                    with pytest.raises(psycopg.errors.CheckViolation):
                        await cur.execute(
                            """
                            INSERT INTO code_chunks (
                                chunk_id, repo_full_name, commit_sha, file_path,
                                start_line, end_line, symbol_name, chunk_kind,
                                content, identifier_text, embedding
                            ) VALUES (%s, %s, %s, %s, 1, 2, %s, %s, %s, %s, %s::vector)
                            """,
                            (
                                uuid.uuid4(),
                                repo,
                                sha,
                                "src/app.py",
                                "bad_fn",
                                "closure",
                                "def bad_fn(): pass\n",
                                "bad fn",
                                vec,
                            ),
                        )

                    await cur.execute(
                        """
                        INSERT INTO code_chunks (
                            chunk_id, repo_full_name, commit_sha, file_path,
                            start_line, end_line, symbol_name, chunk_kind,
                            content, identifier_text, embedding
                        ) VALUES (%s, %s, %s, %s, 1, 2, %s, %s, %s, %s, %s::vector)
                        """,
                        (
                            uuid.uuid4(),
                            repo,
                            sha,
                            "src/scheduler.py",
                            "ensure_acyclic",
                            "function",
                            "def ensure_acyclic(): pass\n",
                            "ensure acyclic ensure_acyclic",
                            vec,
                        ),
                    )
                    inserted = True

                async with conn.transaction():
                    async with conn.cursor() as cur:
                        await cur.execute("SET LOCAL enable_seqscan = off")
                        await cur.execute("SET LOCAL pg_trgm.similarity_threshold = 0.3")

                        await cur.execute(
                            "EXPLAIN (FORMAT TEXT) SELECT chunk_id FROM code_chunks "
                            "WHERE identifier_tsv @@ to_tsquery('simple', %s)",
                            ("ensure | acyclic",),
                        )
                        tsv_plan = "\n".join(row["QUERY PLAN"] for row in await cur.fetchall())
                        assert "idx_code_chunks_identifier_tsv_gin" in tsv_plan

                        await cur.execute(
                            "EXPLAIN (FORMAT TEXT) SELECT chunk_id FROM code_chunks "
                            "WHERE symbol_name %% %s",
                            ("ensure_acyclic",),
                        )
                        sym_plan = "\n".join(row["QUERY PLAN"] for row in await cur.fetchall())
                        assert "idx_code_chunks_symbol_trgm_gin" in sym_plan

                        await cur.execute(
                            "EXPLAIN (FORMAT TEXT) SELECT chunk_id FROM code_chunks "
                            "WHERE file_path %% %s",
                            ("src/scheduler.py",),
                        )
                        path_plan = "\n".join(row["QUERY PLAN"] for row in await cur.fetchall())
                        assert "idx_code_chunks_file_path_trgm_gin" in path_plan

                async with conn.cursor() as cur:
                    with pytest.raises(psycopg.errors.CheckViolation):
                        await cur.execute(
                            """
                            INSERT INTO jobs (
                                thread_id, idempotency_key, repo_full_name, head_sha,
                                base_branch, workflow_run_id, status
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                            """,
                            (uuid.uuid4(), uuid.uuid4().hex, repo, sha, "main", 1, "bad_status"),
                        )

                    await cur.execute(
                        """
                        INSERT INTO jobs (
                            thread_id, idempotency_key, repo_full_name, head_sha,
                            base_branch, workflow_run_id, status
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (job_tid, uuid.uuid4().hex, repo, sha, "main", 1, "queued"),
                    )
                    job_inserted = True

                    with pytest.raises(psycopg.errors.CheckViolation):
                        await cur.execute(
                            """
                            INSERT INTO run_audit_logs (thread_id, event_type, payload)
                            VALUES (%s, %s, '{}'::jsonb)
                            """,
                            (job_tid, "INVALID_EVENT"),
                        )

                    await cur.execute(
                        """
                        INSERT INTO run_audit_logs (thread_id, event_type, payload)
                        VALUES (%s, %s, %s::jsonb)
                        """,
                        (job_tid, "INJECTION_ALERT", '{"ok": true}'),
                    )

                    with pytest.raises(psycopg.errors.ForeignKeyViolation):
                        await cur.execute(
                            "DELETE FROM jobs WHERE thread_id = %s",
                            (job_tid,),
                        )
        finally:
            try:
                async with pool.connection() as conn:
                    async with conn.cursor() as cur:
                        if job_inserted:
                            await cur.execute(
                                "DELETE FROM run_audit_logs WHERE thread_id = %s",
                                (job_tid,),
                            )
                            await cur.execute(
                                "DELETE FROM jobs WHERE thread_id = %s",
                                (job_tid,),
                            )
                        if inserted:
                            await cur.execute(
                                "DELETE FROM code_chunks WHERE repo_full_name = %s",
                                (repo,),
                            )
            finally:
                await pool.close()

    asyncio.run(_run())
