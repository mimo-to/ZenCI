from __future__ import annotations

import asyncio
import math
import os
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from zenci.config import Settings
from zenci.db import create_pool, format_vector, migrate
from zenci.retrieval.index import (
    OpenAIEmbedder,
    assemble_context_snippets,
    build_retrieval_query,
    extract_stack_trace_slices,
    get_commit_diff,
    index_repository,
    query_dense,
    query_lexical,
    rank_unique_files,
    retrieve_git_diff_rg,
    retrieve_hybrid,
)
from zenci.sanitizer import sanitize_ci_failure
from zenci.schemas import RetrievedSnippet, StackTraceFrame


def _make_response(
    vectors: list[tuple[int | bool | str | None, list[float]]], *, total_tokens: int | None = 12
) -> SimpleNamespace:
    data = [SimpleNamespace(index=idx, embedding=vec) for idx, vec in vectors]
    usage = None if total_tokens is None else SimpleNamespace(prompt_tokens=total_tokens)
    return SimpleNamespace(data=data, usage=usage)


def _unit_vec(seed: float = 0.01) -> list[float]:
    return [seed] * 1536


def _status_error(
    status_code: int, *, retry_after: str | None = None, no_response: bool = False
) -> openai.APIStatusError:
    req = httpx2.Request("POST", "https://api.example.com/v1/embeddings")
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    resp = httpx2.Response(status_code, headers=headers, request=req)
    cls = openai.RateLimitError if status_code == 429 else openai.APIStatusError
    err = cls(f"HTTP {status_code}", response=resp, body=None)
    if no_response:
        err.response = None  # type: ignore[assignment]
    return err


class _FakeEmbeddings:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return await self._handler(kwargs, len(self.calls))


class _FakeClient:
    def __init__(self, handler: Any) -> None:
        self.embeddings = _FakeEmbeddings(handler)


def test_embedder_empty_batches_dimensions_and_usage_none() -> None:
    async def _run() -> None:
        async def _ok(kwargs: dict[str, Any], _call: int) -> Any:
            assert "temperature" not in kwargs
            assert "top_p" not in kwargs
            batch = kwargs["input"]
            # Reverse order to prove sorting by .index.
            return _make_response(
                [(i, _unit_vec(float(i + 1))) for i in reversed(range(len(batch)))],
                total_tokens=None,
            )

        client = _FakeClient(_ok)
        embedder = OpenAIEmbedder(
            model="text-embedding-3-small",
            batch_size=64,
            send_dimensions=True,
            client=client,
        )
        assert await embedder.embed([]) == []
        assert client.embeddings.calls == []

        texts = [f"chunk-{i}" for i in range(130)]
        vecs = await embedder.embed(texts)
        assert len(vecs) == 130
        assert [len(c["input"]) for c in client.embeddings.calls] == [64, 64, 2]
        assert all(c["dimensions"] == 1536 for c in client.embeddings.calls)
        assert vecs[0][0] == 1.0
        assert vecs[63][0] == 64.0
        assert vecs[64][0] == 1.0
        assert embedder.total_tokens == 0
        assert embedder.estimated_cost_usd == 0.0

        client_no_dim = _FakeClient(_ok)
        embedder_no_dim = OpenAIEmbedder(
            model="custom-embed",
            send_dimensions=False,
            client=client_no_dim,
        )
        out = await embedder_no_dim.embed(["hello"])
        assert len(out) == 1 and len(out[0]) == 1536
        assert "dimensions" not in client_no_dim.embeddings.calls[0]

    asyncio.run(_run())


def test_embedder_retries_429_5xx_timeout_and_fails_fast_on_4xx() -> None:
    async def _run() -> None:
        sleeps: list[float] = []
        now = datetime(2026, 12, 28, 12, 0, 0, tzinfo=UTC)

        async def _fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        # Numeric Retry-After + HTTP-date (naive datetime treated as UTC) + final success.
        http_date_naive = format_datetime((now + timedelta(seconds=7)).replace(tzinfo=None))

        async def _retry_429(_kwargs: dict[str, Any], call: int) -> Any:
            if call == 1:
                raise _status_error(429, retry_after="4.5")
            if call == 2:
                raise _status_error(429, retry_after=http_date_naive)
            return _make_response([(0, _unit_vec())], total_tokens=10)

        embedder = OpenAIEmbedder(
            model="m",
            max_attempts=3,
            client=_FakeClient(_retry_429),
            sleep_fn=_fake_sleep,
            now_fn=lambda: now,
            jitter_fn=lambda: 0.1,
        )
        res = await embedder.embed(["a"])
        assert len(res) == 1
        assert sleeps == pytest.approx([4.6, 7.1])
        assert embedder.rate_limit_wait_ms == pytest.approx(11_700.0)
        assert embedder.total_tokens == 10

        # Exhausted max_attempts=3 must NOT sleep after final attempt.
        sleeps.clear()

        async def _always_503(_kwargs: dict[str, Any], _call: int) -> Any:
            raise _status_error(503)

        client_503 = _FakeClient(_always_503)
        embedder_503 = OpenAIEmbedder(
            model="m",
            max_attempts=3,
            client=client_503,
            sleep_fn=_fake_sleep,
            jitter_fn=lambda: 0.0,
        )
        with pytest.raises(openai.APIStatusError):
            await embedder_503.embed(["a"])
        assert len(client_503.embeddings.calls) == 3
        assert sleeps == [1.0, 2.0]

        # Timeout retries cleanly.
        sleeps.clear()
        req = httpx2.Request("POST", "https://api.example.com/v1/embeddings")

        async def _timeout_then_ok(_kwargs: dict[str, Any], call: int) -> Any:
            if call == 1:
                raise openai.APITimeoutError(request=req)
            return _make_response([(0, _unit_vec())], total_tokens=5)

        embedder_to = OpenAIEmbedder(
            model="m",
            max_attempts=3,
            client=_FakeClient(_timeout_then_ok),
            sleep_fn=_fake_sleep,
            jitter_fn=lambda: 0.0,
        )
        assert len(await embedder_to.embed(["a"])) == 1
        assert sleeps == [1.0]

        # Non-retryable 4xx status codes fail immediately with zero sleeps.
        for code in (400, 401, 403, 404, 422):
            sleeps.clear()

            async def _bad_4xx(_kwargs: dict[str, Any], _call: int, c: int = code) -> Any:
                raise _status_error(c)

            client_4xx = _FakeClient(_bad_4xx)
            emb_4xx = OpenAIEmbedder(
                model="m",
                max_attempts=3,
                client=client_4xx,
                sleep_fn=_fake_sleep,
            )
            with pytest.raises(openai.APIStatusError):
                await emb_4xx.embed(["a"])
            assert len(client_4xx.embeddings.calls) == 1
            assert sleeps == []

    asyncio.run(_run())


def test_embedder_retry_after_edge_cases() -> None:
    async def _run() -> None:
        cases = [
            ("-5", False, 0.2),
            ("999", False, 30.0),
            ("NaN", False, 1.2),
            ("Inf", False, 1.2),
            ("not-a-date", False, 1.2),
            (None, True, 1.2),
        ]
        for header, no_resp, expected_wait in cases:
            sleeps: list[float] = []

            async def _fake_sleep(seconds: float, s: list[float] = sleeps) -> None:
                s.append(seconds)

            async def _fail_once(
                _kwargs: dict[str, Any],
                call: int,
                h: str | None = header,
                nr: bool = no_resp,
            ) -> Any:
                if call == 1:
                    raise _status_error(429, retry_after=h, no_response=nr)
                return _make_response([(0, _unit_vec())])

            embedder = OpenAIEmbedder(
                model="m",
                max_attempts=2,
                client=_FakeClient(_fail_once),
                sleep_fn=_fake_sleep,
                jitter_fn=lambda: 0.2,
            )
            await embedder.embed(["a"])
            assert sleeps == pytest.approx([expected_wait]), (header, no_resp)

    asyncio.run(_run())


def test_embedder_rejects_bad_index_and_bad_dimensions_without_retry() -> None:
    async def _run() -> None:
        bad_responses = [
            _make_response([(0, _unit_vec()), (0, _unit_vec())]),
            _make_response([(0, _unit_vec()), (2, _unit_vec())]),
            _make_response([(None, _unit_vec()), (None, _unit_vec())]),
            _make_response([(None, _unit_vec()), (0, _unit_vec())]),
            _make_response([(None, _unit_vec()), (2, _unit_vec())]),
            _make_response([(False, _unit_vec()), (1, _unit_vec())]),
            _make_response([("0", _unit_vec()), (1, _unit_vec())]),
            _make_response([(0, _unit_vec())]),
            _make_response([(0, [0.1] * 1535), (1, _unit_vec())]),
            _make_response([(0, [math.nan] + [0.0] * 1535), (1, _unit_vec())]),
            _make_response([(0, [True] + [0.0] * 1535), (1, _unit_vec())]),
        ]
        for resp in bad_responses:

            async def _handler(_kwargs: dict[str, Any], _call: int, r: Any = resp) -> Any:
                return r

            client = _FakeClient(_handler)
            embedder = OpenAIEmbedder(model="m", max_attempts=3, client=client)
            with pytest.raises(ValueError):
                await embedder.embed(["a", "b"])
            assert len(client.embeddings.calls) == 1

    asyncio.run(_run())


def test_embedder_accepts_omitted_zero_index_from_proto3() -> None:
    async def _run() -> None:
        v0, v1, v2 = _unit_vec(0.1), _unit_vec(0.2), _unit_vec(0.3)

        async def _single(_kwargs: dict[str, Any], _call: int) -> Any:
            return _make_response([(None, v0)], total_tokens=None)

        async def _batch(_kwargs: dict[str, Any], _call: int) -> Any:
            return _make_response([(1, v1), (None, v0), (2, v2)], total_tokens=None)

        single = await OpenAIEmbedder(model="m", client=_FakeClient(_single)).embed(["a"])
        assert single == [v0]
        batch = await OpenAIEmbedder(model="m", client=_FakeClient(_batch)).embed(["a", "b", "c"])
        assert batch == [v0, v1, v2]

    asyncio.run(_run())


def test_embedder_from_settings_parses_extra_headers_and_validates_model() -> None:
    settings_missing = Settings(embedding_model=None)
    with pytest.raises(ValueError, match="EMBEDDING_MODEL"):
        OpenAIEmbedder.from_settings(settings_missing)

    settings_bad_hdr = Settings(
        embedding_model="m",
        embedding_api_key="sk-test",
        embedding_extra_headers_json='{"X-Bad": "a\\nb"}',
    )
    with pytest.raises(ValueError):
        OpenAIEmbedder.from_settings(settings_bad_hdr)

    captured: dict[str, Any] = {}

    class _RecordingClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    import zenci.retrieval.index as index_mod

    orig = index_mod.openai.AsyncOpenAI
    index_mod.openai.AsyncOpenAI = _RecordingClient  # type: ignore[misc]
    try:
        emb = OpenAIEmbedder.from_settings(
            Settings(
                embedding_model="m",
                embedding_api_key="sk-test",
                embedding_base_url="https://proxy.example.com/v1",
                embedding_extra_headers_json='{"X-Tenant": "acme"}',
                embedding_timeout_s=30.0,
            )
        )
        assert emb.model == "m"
        assert captured["default_headers"] == {"X-Tenant": "acme"}
        assert captured["timeout"] == 30.0
        assert captured["max_retries"] == 0
    finally:
        index_mod.openai.AsyncOpenAI = orig  # type: ignore[misc]


def test_get_commit_diff_handles_nongit_zero_one_two_commits_and_truncation(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    # Non-git directory -> "".
    non_git = tmp_path / "non_git"
    non_git.mkdir()
    assert get_commit_diff(non_git) == ""

    # 0-commit repo -> "".
    empty_repo = tmp_path / "empty"
    empty_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=empty_repo, check=True)
    assert get_commit_diff(empty_repo) == ""

    # 1-commit repo -> "".
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init"],
        cwd=repo,
        check=True,
    )
    assert get_commit_diff(repo) == ""

    # 2-commit repo -> diff truncated UTF-8-safely without replacement char.
    (repo / "a.py").write_text("x = 1\n" + ("# ééééé\n" * 50), encoding="utf-8")
    subprocess.run(["git", "add", "a.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "second"],
        cwd=repo,
        check=True,
    )
    diff = get_commit_diff(repo, max_bytes=121)
    assert "a.py" in diff
    assert len(diff.encode("utf-8")) <= 121
    assert "\ufffd" not in diff

    # Non-HEAD~1 git error raises RuntimeError.
    def _fake_run(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            args=["git"], returncode=128, stdout=b"", stderr=b"fatal: corrupt repository"
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    with pytest.raises(RuntimeError, match="corrupt repository"):
        get_commit_diff(repo)


def test_build_retrieval_query_strips_delimiters_and_markers() -> None:
    raw_log = "FAILED tests/test_a.py::test_x\n" + ("x" * 30_000) + "\nboom_symbol"
    raw_diff = "diff --git a/src/a.py b/src/a.py\n+def boom_symbol(): pass"
    ctx = sanitize_ci_failure(
        raw_log,
        thread_id="550e8400-e29b-41d4-a716-446655440000",
        repo_full_name="acme/demo",
        commit_sha="abc123",
        commit_diff=raw_diff,
        allowlisted_paths=["src/**/*.py"],
    )
    query = build_retrieval_query(ctx)
    assert "tests/test_a.py::test_x" in query
    assert "boom_symbol" in query
    assert "<untrusted_ci_log>" not in query
    assert "</untrusted_ci_log>" not in query
    assert "<untrusted_commit_diff>" not in query
    assert "</untrusted_commit_diff>" not in query
    assert "...[truncated]..." not in query


def test_retrieve_git_diff_rg_filters_paths_binary_and_handles_exit_codes(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "good.py").write_text(
        "def target_token():\n    return target_token\n", encoding="utf-8"
    )
    (repo / "src" / "other.py").write_text("target_token = 1\n", encoding="utf-8")
    (repo / "src" / "bin.py").write_bytes(b"target_token\x00binary")
    (repo / "src" / "badutf8.py").write_bytes(b"target_token = '\xff'\n")
    (repo / "tests" / "test_good.py").write_text("target_token = 2\n", encoding="utf-8")

    assert retrieve_git_diff_rg(repo, ["src/**/*.py"], "a b c") == []
    assert retrieve_git_diff_rg(repo, ["src/**/*.py"], "zzz_no_such_symbol_zzz") == []

    snippets = retrieve_git_diff_rg(repo, ["src/**/*.py"], "check target_token now")
    assert [s.file_path for s in snippets] == ["src/good.py", "src/other.py"]
    assert snippets[0].source == "git_diff_rg"
    assert snippets[0].score > snippets[1].score

    # Leading-dash token must not trigger flag injection; only safe identifier tokens used.
    assert retrieve_git_diff_rg(repo, ["src/**/*.py"], "--glob target_token") != []

    def _exit2(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["rg"], returncode=2, stdout="", stderr="bad regex")

    monkeypatch.setattr(subprocess, "run", _exit2)
    with pytest.raises(RuntimeError, match="bad regex"):
        retrieve_git_diff_rg(repo, ["src/**/*.py"], "target_token")

    def _missing(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError("rg not found")

    monkeypatch.setattr(subprocess, "run", _missing)
    with pytest.raises(RuntimeError, match="rg"):
        retrieve_git_diff_rg(repo, ["src/**/*.py"], "target_token")


def test_extract_stack_trace_slices_merges_windows_and_respects_policy(tmp_path: Any) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    content = "\n".join(f"line_{i} = {i}" for i in range(1, 201)) + "\n"
    (repo / "src" / "mod.py").write_text(content, encoding="utf-8")
    (repo / "src" / "bin.py").write_bytes(b"a\x00b\n")
    (repo / "tests" / "test_mod.py").write_text("assert False\n", encoding="utf-8")

    frames = [
        StackTraceFrame(file_path="src/mod.py", line_no=20),
        StackTraceFrame(
            file_path="src/mod.py", line_no=70
        ),  # overlaps/adjacent with [1,50]+[40,100]
        StackTraceFrame(file_path="src/mod.py", line_no=180),  # separate [150,200]
        StackTraceFrame(file_path="src/mod.py", line_no=500),  # past EOF -> skipped
        StackTraceFrame(file_path="tests/test_mod.py", line_no=1),  # denied -> skipped
        StackTraceFrame(file_path="src/bin.py", line_no=1),  # binary -> skipped
        StackTraceFrame(file_path="../escape.py", line_no=1),  # policy violation -> skipped
        StackTraceFrame(file_path="src/missing.py", line_no=1),  # missing -> skipped
    ]
    slices = extract_stack_trace_slices(repo, ["src/**/*.py"], frames, context_lines=30)
    assert [(s.file_path, s.start_line, s.end_line) for s in slices] == [
        ("src/mod.py", 1, 100),
        ("src/mod.py", 150, 200),
    ]
    assert all(s.source == "stack_trace" for s in slices)


def test_assemble_context_snippets_and_rank_unique_files() -> None:
    def _snip(path: str, start: int, end: int, chars: int, source: Any) -> RetrievedSnippet:
        body = "a" * chars
        return RetrievedSnippet(
            file_path=path,
            start_line=start,
            end_line=end,
            symbol_name="fn",
            content=body,
            score=1.0,
            source=source,
            estimated_tokens=chars // 4,
        )

    anchors = [_snip("src/a.py", 1, 10, 400, "stack_trace")]
    ranked = [
        _snip("src/a.py", 1, 10, 400, "hybrid_rrf"),  # duplicate span
        _snip("src/b.py", 1, 10, 800, "hybrid_rrf"),  # exceeds remaining budget if budget=200
        _snip("src/c.py", 1, 10, 200, "hybrid_rrf"),  # fits
    ]
    assembled = assemble_context_snippets(anchors, ranked, max_tokens=200)
    assert [(s.file_path, s.start_line) for s in assembled] == [("src/a.py", 1), ("src/c.py", 1)]
    assert sum(len(s.content) // 4 for s in assembled) <= 200

    assert rank_unique_files(
        [
            _snip("src/b.py", 1, 2, 4, "hybrid_rrf"),
            _snip("src/a.py", 1, 2, 4, "hybrid_rrf"),
            _snip("src/b.py", 5, 6, 4, "hybrid_rrf"),
        ]
    ) == ["src/b.py", "src/a.py"]


class _FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self.calls: list[list[str]] = []
        self._vectors = vectors or {}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vectors.get(t, _unit_vec(0.01)) for t in texts]


class _FakeDbCursor:
    def __init__(self, db: _FakeDbPool) -> None:
        self._db = db
        self._rows: list[dict[str, Any]] = []

    async def execute(self, sql: str, params: Any = None) -> None:
        self._db.events.append(("exec", sql, params))
        if self._db.fail_on and self._db.fail_on in sql:
            raise RuntimeError(f"injected failure on {self._db.fail_on}")
        if "SELECT EXISTS" in sql:
            self._rows = [{"exists": self._db.exists}]
            return
        if "DELETE FROM code_chunks" in sql:
            self._rows = []
            return
        if "embedding <=>" in sql:
            self._rows = list(self._db.dense_rows)
            return
        if "identifier_tsv @@" in sql:
            self._rows = list(self._db.tsv_rows)
            return
        if "symbol_name %%" in sql:
            self._rows = list(self._db.sym_rows)
            return
        if "file_path %%" in sql:
            self._rows = list(self._db.path_rows)
            return
        self._rows = []

    async def executemany(self, sql: str, params_seq: Any) -> None:
        rows = list(params_seq)
        self._db.events.append(("executemany", sql, rows))
        if self._db.fail_on == "executemany":
            raise RuntimeError("partial insert failure")
        self._db.inserted_rows.extend(rows)

    async def fetchone(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeDbConn:
    def __init__(self, db: _FakeDbPool) -> None:
        self._db = db

    @asynccontextmanager
    async def transaction(self) -> Any:
        self._db.events.append(("tx_begin", "", None))
        try:
            yield
        except BaseException:
            self._db.events.append(("tx_rollback", "", None))
            raise
        else:
            self._db.events.append(("tx_commit", "", None))

    @asynccontextmanager
    async def cursor(self) -> Any:
        yield _FakeDbCursor(self._db)


class _FakeDbPool:
    def __init__(
        self,
        *,
        exists: bool = False,
        fail_on: str | None = None,
        dense_rows: list[dict[str, Any]] | None = None,
        tsv_rows: list[dict[str, Any]] | None = None,
        sym_rows: list[dict[str, Any]] | None = None,
        path_rows: list[dict[str, Any]] | None = None,
    ) -> None:
        self.exists = exists
        self.fail_on = fail_on
        self.dense_rows = dense_rows or []
        self.tsv_rows = tsv_rows or []
        self.sym_rows = sym_rows or []
        self.path_rows = path_rows or []
        self.events: list[tuple[str, str, Any]] = []
        self.inserted_rows: list[Any] = []

    @asynccontextmanager
    async def connection(self) -> Any:
        yield _FakeDbConn(self)


def test_index_repository_cache_hit_zero_chunks_and_atomic_replace(tmp_path: Any) -> None:
    async def _run() -> None:
        repo = tmp_path / "repo"
        (repo / "src").mkdir(parents=True)
        (repo / "src" / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")

        # Cache hit returns 0 without calling embedder.
        hit_pool = _FakeDbPool(exists=True)
        hit_embedder = _FakeEmbedder()
        assert (
            await index_repository(
                hit_pool,  # type: ignore[arg-type]
                repo_full_name="acme/demo",
                commit_sha="sha1",
                repo_root=repo,
                allowlisted_paths=["src/**/*.py"],
                embedder=hit_embedder,
            )
            == 0
        )
        assert hit_embedder.calls == []

        # 0-chunk repo returns 0, stores 0 rows, and never calls embedder.
        empty_repo = tmp_path / "empty_repo"
        (empty_repo / "src").mkdir(parents=True)
        (empty_repo / "src" / "__init__.py").write_text("", encoding="utf-8")
        empty_pool = _FakeDbPool(exists=False)
        empty_embedder = _FakeEmbedder()
        assert (
            await index_repository(
                empty_pool,  # type: ignore[arg-type]
                repo_full_name="acme/empty",
                commit_sha="sha0",
                repo_root=empty_repo,
                allowlisted_paths=["src/**/*.py"],
                embedder=empty_embedder,
            )
            == 0
        )
        assert empty_embedder.calls == []
        assert empty_pool.inserted_rows == []

        # force=True on 0-chunk repo still deletes stale rows inside transaction.
        clear_pool = _FakeDbPool(exists=True)
        assert (
            await index_repository(
                clear_pool,  # type: ignore[arg-type]
                repo_full_name="acme/empty",
                commit_sha="sha0",
                repo_root=empty_repo,
                allowlisted_paths=["src/**/*.py"],
                embedder=empty_embedder,
                force=True,
            )
            == 0
        )
        event_kinds = [e[0] for e in clear_pool.events]
        assert "tx_begin" in event_kinds and "tx_commit" in event_kinds
        assert any("DELETE FROM code_chunks" in e[1] for e in clear_pool.events)

        # Initial / force index wraps DELETE + executemany INSERT in one transaction.
        ok_pool = _FakeDbPool(exists=False)
        ok_embedder = _FakeEmbedder()
        count = await index_repository(
            ok_pool,  # type: ignore[arg-type]
            repo_full_name="acme/demo",
            commit_sha="sha1",
            repo_root=repo,
            allowlisted_paths=["src/**/*.py"],
            embedder=ok_embedder,
            force=True,
        )
        assert count == 1
        assert len(ok_embedder.calls) == 1
        assert len(ok_pool.inserted_rows) == 1
        tx_start = next(i for i, e in enumerate(ok_pool.events) if e[0] == "tx_begin")
        del_idx = next(i for i, e in enumerate(ok_pool.events) if "DELETE FROM code_chunks" in e[1])
        ins_idx = next(i for i, e in enumerate(ok_pool.events) if e[0] == "executemany")
        tx_end = next(i for i, e in enumerate(ok_pool.events) if e[0] == "tx_commit")
        assert tx_start < del_idx < ins_idx < tx_end

        # Partial failure rolls back DELETE + INSERT cleanly.
        fail_pool = _FakeDbPool(exists=False, fail_on="executemany")
        with pytest.raises(RuntimeError, match="partial insert failure"):
            await index_repository(
                fail_pool,  # type: ignore[arg-type]
                repo_full_name="acme/demo",
                commit_sha="sha1",
                repo_root=repo,
                allowlisted_paths=["src/**/*.py"],
                embedder=ok_embedder,
                force=True,
            )
        assert any(e[0] == "tx_rollback" for e in fail_pool.events)

    asyncio.run(_run())


def _chunk_row(path: str, start: int, end: int, sym: str, score: float) -> dict[str, Any]:
    return {
        "file_path": path,
        "start_line": start,
        "end_line": end,
        "symbol_name": sym,
        "content": f"def {sym}(): pass",
        "score": score,
    }


def test_query_dense_lexical_and_hybrid_rrf_sql_and_fusion() -> None:
    async def _run() -> None:
        # Empty query tokens skip DB entirely.
        empty_pool = _FakeDbPool()
        assert (
            await query_lexical(
                empty_pool,  # type: ignore[arg-type]
                repo_full_name="acme/demo",
                commit_sha="sha1",
                query="a ! ?",
            )
            == []
        )
        assert empty_pool.events == []

        dense_rows = [
            _chunk_row("src/dense_only.py", 1, 5, "d", 0.9),
            _chunk_row("src/both.py", 1, 5, "b", 0.8),
        ]
        tsv_rows = [
            _chunk_row("src/both.py", 1, 5, "b", 2.0),
            _chunk_row("src/lex_only.py", 1, 5, "l", 1.0),
        ]
        sym_rows = [_chunk_row("src/both.py", 1, 5, "b", 0.7)]
        path_rows = [_chunk_row("src/path_hit.py", 1, 5, "p", 0.6)]
        pool = _FakeDbPool(
            dense_rows=dense_rows,
            tsv_rows=tsv_rows,
            sym_rows=sym_rows,
            path_rows=path_rows,
        )

        dense = await query_dense(
            pool,  # type: ignore[arg-type]
            repo_full_name="acme/demo",
            commit_sha="sha1",
            query_embedding=_unit_vec(0.1),
        )
        assert [s.file_path for s in dense] == ["src/dense_only.py", "src/both.py"]
        assert all(s.source == "dense" for s in dense)

        pool.events.clear()
        lexical = await query_lexical(
            pool,  # type: ignore[arg-type]
            repo_full_name="acme/demo",
            commit_sha="sha1",
            query="ensureAcyclic src/both.py",
            rrf_k=60,
            top_k=8,
        )
        assert lexical[0].file_path == "src/both.py"
        assert all(s.source == "lexical" for s in lexical)
        sql_log = "\n".join(e[1] for e in pool.events if e[0] == "exec")
        assert "SET LOCAL pg_trgm.similarity_threshold = 0.3" in sql_log
        assert "symbol_name %%" in sql_log
        assert "file_path %%" in sql_log
        assert "to_tsquery('simple'" in sql_log
        assert any(e[0] == "tx_begin" for e in pool.events)

        # Hybrid RRF ranks src/both.py highest (present in dense rank 2 + tsv rank 1 + sym rank 1).
        hybrid = await retrieve_hybrid(
            pool,  # type: ignore[arg-type]
            repo_full_name="acme/demo",
            commit_sha="sha1",
            query="ensureAcyclic src/both.py",
            query_embedding=_unit_vec(0.1),
            rrf_k=60,
            top_k=3,
        )
        assert len(hybrid) == 3
        assert hybrid[0].file_path == "src/both.py"
        assert hybrid[0].source == "hybrid_rrf"
        expected_both = (1.0 / 62) + (1.0 / 61) + (1.0 / 61)
        assert hybrid[0].score == pytest.approx(expected_both)

    asyncio.run(_run())


@pytest.mark.postgres
def test_postgres_index_replace_isolation_and_hybrid_rrf(tmp_path: Any) -> None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        pytest.skip("DATABASE_URL not set")

    async def _run() -> None:
        pool = create_pool(database_url, min_size=1, max_size=2)
        await pool.open()
        repo_a = f"test/s4-a-{uuid.uuid4().hex[:8]}"
        repo_b = f"test/s4-b-{uuid.uuid4().hex[:8]}"
        sha = "abc123"
        try:
            await migrate(pool)
            repo_dir = tmp_path / "repo"
            (repo_dir / "src").mkdir(parents=True)
            mod = repo_dir / "src" / "scheduler.py"
            mod.write_text(
                "def ensure_acyclic(graph):\n    return graph\n\ndef orphan_fn():\n    return 0\n",
                encoding="utf-8",
            )
            embedder = _FakeEmbedder()
            first = await index_repository(
                pool,
                repo_full_name=repo_a,
                commit_sha=sha,
                repo_root=repo_dir,
                allowlisted_paths=["src/**/*.py"],
                embedder=embedder,
            )
            assert first == 2

            # Shifted lines + removed orphan_fn on force=True must leave zero orphan rows.
            mod.write_text("\n\ndef ensure_acyclic(graph):\n    return graph\n", encoding="utf-8")
            second = await index_repository(
                pool,
                repo_full_name=repo_a,
                commit_sha=sha,
                repo_root=repo_dir,
                allowlisted_paths=["src/**/*.py"],
                embedder=embedder,
                force=True,
            )
            assert second == 1

            async with pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(
                        "SELECT symbol_name, start_line, end_line FROM code_chunks "
                        "WHERE repo_full_name = %s AND commit_sha = %s",
                        (repo_a, sha),
                    )
                    rows = await cur.fetchall()
            assert len(rows) == 1
            assert rows[0]["symbol_name"] == "ensure_acyclic"
            assert rows[0]["start_line"] == 3

            # Different repo_full_name is isolated.
            assert (
                await retrieve_hybrid(
                    pool,
                    repo_full_name=repo_b,
                    commit_sha=sha,
                    query="ensure_acyclic",
                    query_embedding=[0.01] * 1536,
                )
                == []
            )
            hits = await retrieve_hybrid(
                pool,
                repo_full_name=repo_a,
                commit_sha=sha,
                query="ensure_acyclic scheduler.py",
                query_embedding=[0.01] * 1536,
            )
            assert [h.file_path for h in hits] == ["src/scheduler.py"]
            assert hits[0].source == "hybrid_rrf"

            # Verify EXPLAIN uses indexes under enable_seqscan = off.
            vec_lit = format_vector([0.01] * 1536)
            async with pool.connection() as conn:
                async with conn.transaction():
                    async with conn.cursor() as cur:
                        await cur.execute("SET LOCAL enable_seqscan = off")
                        await cur.execute("SET LOCAL pg_trgm.similarity_threshold = 0.3")
                        await cur.execute(
                            "EXPLAIN (FORMAT TEXT) SELECT chunk_id FROM code_chunks "
                            "ORDER BY embedding <=> %s::vector LIMIT 5",
                            (vec_lit,),
                        )
                        hnsw_plan = "\n".join(r["QUERY PLAN"] for r in await cur.fetchall())
                        assert "idx_code_chunks_embedding_hnsw" in hnsw_plan
                        await cur.execute(
                            "EXPLAIN (FORMAT TEXT) SELECT chunk_id FROM code_chunks "
                            "WHERE identifier_tsv @@ to_tsquery('simple', %s)",
                            ("ensure | acyclic",),
                        )
                        tsv_plan = "\n".join(r["QUERY PLAN"] for r in await cur.fetchall())
                        assert "idx_code_chunks_identifier_tsv_gin" in tsv_plan
                        await cur.execute(
                            "EXPLAIN (FORMAT TEXT) SELECT chunk_id FROM code_chunks "
                            "WHERE symbol_name %% %s",
                            ("ensure_acyclic",),
                        )
                        sym_plan = "\n".join(r["QUERY PLAN"] for r in await cur.fetchall())
                        assert "idx_code_chunks_symbol_trgm_gin" in sym_plan
                        await cur.execute(
                            "EXPLAIN (FORMAT TEXT) SELECT chunk_id FROM code_chunks "
                            "WHERE file_path %% %s",
                            ("src/scheduler.py",),
                        )
                        path_plan = "\n".join(r["QUERY PLAN"] for r in await cur.fetchall())
                        assert "idx_code_chunks_file_path_trgm_gin" in path_plan
        finally:
            try:
                async with pool.connection() as conn:
                    async with conn.cursor() as cur:
                        await cur.execute(
                            "DELETE FROM code_chunks WHERE repo_full_name IN (%s, %s)",
                            (repo_a, repo_b),
                        )
            finally:
                await pool.close()

    asyncio.run(_run())
