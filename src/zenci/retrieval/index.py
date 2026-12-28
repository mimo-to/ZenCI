from __future__ import annotations

import asyncio
import errno
import math
import os
import random
import re
import stat
import subprocess
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, Self

import openai
from psycopg_pool import AsyncConnectionPool

from zenci.config import Settings, parse_extra_headers
from zenci.db import format_vector
from zenci.patcher import PatchError, _git_env, validate_repo_path
from zenci.retrieval.chunker import chunk_repository, split_identifiers
from zenci.schemas import FailureContext, RetrievalSource, RetrievedSnippet, StackTraceFrame

_DEFAULT_EMBEDDING_DIM = 1536
_MAX_RETRY_WAIT_S = 30.0
_MAX_JITTER_S = 0.25
_DEFAULT_DIFF_MAX_BYTES = 10_240
_DEFAULT_CONTEXT_TOKENS = 12_000
_RG_MAX_TOKENS = 32
_RG_MAX_LINES = 200
_TSV_MAX_TOKENS = 64
_TRGM_MAX_CHARS = 200
_TRGM_SIMILARITY_THRESHOLD = 0.3

_TSV_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_TRGM_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]+")

_INSERT_CHUNK_SQL = """
INSERT INTO code_chunks (
    chunk_id, repo_full_name, commit_sha, file_path,
    start_line, end_line, symbol_name, chunk_kind,
    imports_header, enclosing_class, content, identifier_text, embedding
) VALUES (
    %s, %s, %s, %s,
    %s, %s, %s, %s,
    %s, %s, %s, %s, %s::vector
)
"""

_GIT_COMMIT_DIFF_ARGS = (
    "git",
    "-c",
    "core.pager=cat",
    "-c",
    "core.autocrlf=false",
    "diff",
    "--no-color",
    "--no-ext-diff",
    "HEAD~1..HEAD",
)
_STRIP_QUERY_TAGS_RE = re.compile(
    r"(?i)</?untrusted_(?:ci_log|commit_diff)>|\.\.\.\[truncated\]\.\.\."
)
_RG_SAFE_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _validate_vector(values: Sequence[float], expected_dim: int) -> list[float]:
    if isinstance(values, (str, bytes, bytearray, memoryview)):
        raise ValueError("embedding must be a sequence of finite floats")
    if len(values) != expected_dim:
        raise ValueError(f"expected embedding dimension {expected_dim}, got {len(values)}")
    out: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("embedding elements must be finite numbers, not bool")
        try:
            value = float(item)
        except OverflowError as exc:
            raise ValueError("embedding elements must be finite (no overflow)") from exc
        if not math.isfinite(value):
            raise ValueError("embedding elements must be finite (no NaN or Inf)")
        out.append(value)
    return out


def _parse_retry_after_seconds(
    response: Any,
    *,
    now_fn: Callable[[], datetime],
) -> float | None:
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after")
    if raw is None or not str(raw).strip():
        return None
    text = str(raw).strip()
    try:
        numeric = float(text)
    except ValueError:
        numeric = math.nan
    else:
        if math.isfinite(numeric):
            return max(0.0, min(_MAX_RETRY_WAIT_S, numeric))
        return None

    try:
        parsed = parsedate_to_datetime(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    now = now_fn()
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    delta = (parsed - now).total_seconds()
    if not math.isfinite(delta):
        return None
    return max(0.0, min(_MAX_RETRY_WAIT_S, delta))


def _retry_delay_s(
    response: Any,
    attempt: int,
    *,
    now_fn: Callable[[], datetime],
    jitter_fn: Callable[[], float],
) -> float:
    parsed = _parse_retry_after_seconds(response, now_fn=now_fn)
    base = parsed if parsed is not None else min(_MAX_RETRY_WAIT_S, float(2 ** (attempt - 1)))
    return min(_MAX_RETRY_WAIT_S, base + max(0.0, jitter_fn()))


def _extract_usage_tokens(usage: Any) -> int:
    if usage is None:
        return 0
    for attr in ("prompt_tokens", "total_tokens"):
        value = getattr(usage, attr, None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return 0


class OpenAIEmbedder:
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        embedding_dim: int = _DEFAULT_EMBEDDING_DIM,
        send_dimensions: bool = True,
        batch_size: int = 64,
        timeout_s: float = 30.0,
        max_attempts: int = 3,
        input_usd_per_1m: float = 0.0,
        estimated_paid_input_usd_per_1m: float = 0.02,
        client: Any | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
        jitter_fn: Callable[[], float] = lambda: random.uniform(0.0, _MAX_JITTER_S),
    ) -> None:
        if not model or not model.strip():
            raise ValueError("embedding model must be non-empty")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if timeout_s <= 0 or not math.isfinite(timeout_s):
            raise ValueError("timeout_s must be finite and > 0")

        self.model = model
        self.embedding_dim = embedding_dim
        self.batch_size = batch_size
        self.max_attempts = max_attempts
        self.total_tokens = 0
        self.estimated_cost_usd = 0.0
        self.estimated_paid_cost_usd = 0.0
        self.rate_limit_wait_ms = 0.0

        self._send_dimensions = send_dimensions
        self._input_usd_per_1m = input_usd_per_1m
        self._estimated_paid_input_usd_per_1m = estimated_paid_input_usd_per_1m
        self._sleep_fn = sleep_fn
        self._now_fn = now_fn
        self._jitter_fn = jitter_fn
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            headers = dict(extra_headers) if extra_headers else None
            self._client = openai.AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                default_headers=headers,
                timeout=timeout_s,
                max_retries=0,
            )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        client: Any | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
        jitter_fn: Callable[[], float] = lambda: random.uniform(0.0, _MAX_JITTER_S),
    ) -> Self:
        if not settings.embedding_model:
            raise ValueError("EMBEDDING_MODEL is required")
        extra_headers = parse_extra_headers(settings.embedding_extra_headers_json)
        return cls(
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            extra_headers=extra_headers,
            embedding_dim=settings.embedding_dim,
            send_dimensions=settings.embedding_send_dimensions,
            batch_size=settings.embedding_batch_size,
            timeout_s=settings.embedding_timeout_s,
            max_attempts=settings.embedding_max_attempts,
            input_usd_per_1m=settings.embedding_input_usd_per_1m,
            estimated_paid_input_usd_per_1m=settings.embedding_estimated_paid_input_usd_per_1m,
            client=client,
            sleep_fn=sleep_fn,
            now_fn=now_fn,
            jitter_fn=jitter_fn,
        )

    async def aclose(self) -> None:
        if self._owns_client and hasattr(self._client, "close"):
            await self._client.close()

    async def _embed_batch(self, batch: Sequence[str]) -> list[list[float]]:
        kwargs: dict[str, Any] = {"model": self.model, "input": list(batch)}
        if self._send_dimensions:
            kwargs["dimensions"] = self.embedding_dim

        response: Any | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = await self._client.embeddings.create(**kwargs)
                break
            except openai.RateLimitError as exc:
                if attempt >= self.max_attempts:
                    raise
                wait_s = _retry_delay_s(
                    getattr(exc, "response", None),
                    attempt,
                    now_fn=self._now_fn,
                    jitter_fn=self._jitter_fn,
                )
                self.rate_limit_wait_ms += wait_s * 1000.0
                await self._sleep_fn(wait_s)
            except openai.APIStatusError as exc:
                if exc.status_code < 500 or attempt >= self.max_attempts:
                    raise
                wait_s = _retry_delay_s(
                    getattr(exc, "response", None),
                    attempt,
                    now_fn=self._now_fn,
                    jitter_fn=self._jitter_fn,
                )
                await self._sleep_fn(wait_s)
            except (openai.APITimeoutError, openai.APIConnectionError):
                if attempt >= self.max_attempts:
                    raise
                wait_s = _retry_delay_s(
                    None,
                    attempt,
                    now_fn=self._now_fn,
                    jitter_fn=self._jitter_fn,
                )
                await self._sleep_fn(wait_s)

        assert response is not None
        data = response.data
        if len(data) != len(batch):
            raise ValueError(f"expected {len(batch)} embeddings, got {len(data)}")
        # Proto3-backed OpenAI-compatible endpoints omit default scalar index=0 in JSON.
        raw_indices = [getattr(item, "index", None) for item in data]
        indices = [0 if idx is None else idx for idx in raw_indices]
        if any(isinstance(i, bool) or not isinstance(i, int) for i in indices) or set(
            indices
        ) != set(range(len(batch))):
            raise ValueError("embedding response indices must equal {0..len(batch)-1}")

        ordered = [item for _, item in sorted(zip(indices, data, strict=True), key=lambda p: p[0])]
        vectors = [_validate_vector(item.embedding, self.embedding_dim) for item in ordered]

        tokens = _extract_usage_tokens(getattr(response, "usage", None))
        if tokens:
            self.total_tokens += tokens
            self.estimated_cost_usd += (tokens / 1_000_000.0) * self._input_usd_per_1m
            self.estimated_paid_cost_usd += (
                tokens / 1_000_000.0
            ) * self._estimated_paid_input_usd_per_1m
        return vectors

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            results.extend(await self._embed_batch(batch))
        return results


def _read_utf8_lines(target: Path) -> list[str] | None:
    try:
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOENT, errno.ENOTDIR, errno.EISDIR):
            return None
        raise
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            return None
        raw = f.read()
    if b"\x00" in raw:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized:
        return []
    return normalized.removesuffix("\n").split("\n")


def get_commit_diff(
    repo_root: Path, *, max_bytes: int = _DEFAULT_DIFF_MAX_BYTES, timeout_s: float = 10.0
) -> str:
    if max_bytes <= 0:
        return ""
    env = _git_env()
    env["LC_ALL"] = "C"
    try:
        proc = subprocess.run(
            _GIT_COMMIT_DIFF_ARGS,
            cwd=repo_root,
            env=env,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"git diff failed: {exc}") from exc

    if proc.returncode == 0:
        return proc.stdout[:max_bytes].decode("utf-8", errors="ignore")

    stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
    stderr_lower = stderr_text.lower()
    if proc.returncode == 129 and "not a git repository" in stderr_lower:
        return ""
    if proc.returncode == 128 and (
        "unknown revision or path not in the working tree" in stderr_lower
        or "ambiguous argument 'head~1..head'" in stderr_lower
        or "does not have any commits" in stderr_lower
    ):
        return ""
    raise RuntimeError(f"git diff failed ({proc.returncode}): {stderr_text}")


def build_retrieval_query(ctx: FailureContext) -> str:
    parts: list[str] = []
    if ctx.failing_test_ids:
        parts.append("\n".join(ctx.failing_test_ids))
    clean_log = _STRIP_QUERY_TAGS_RE.sub("", ctx.sanitized_log).strip()
    if clean_log:
        parts.append(clean_log)
    clean_diff = _STRIP_QUERY_TAGS_RE.sub("", ctx.commit_diff).strip()
    if clean_diff:
        parts.append(clean_diff)
    return "\n\n".join(parts)


def retrieve_git_diff_rg(
    repo_root: Path,
    allowlisted_paths: Sequence[str],
    query: str,
    *,
    top_k: int = 8,
    timeout_s: float = 10.0,
) -> list[RetrievedSnippet]:
    if not allowlisted_paths or top_k <= 0:
        return []
    tokens = list(dict.fromkeys(_RG_SAFE_TOKEN_RE.findall(query)))[:_RG_MAX_TOKENS]
    if not tokens:
        return []

    root = repo_root.resolve()
    e_flags: list[str] = []
    for token in tokens:
        e_flags.extend(("-e", token))
    cmd = [
        "rg",
        "--no-follow",
        "--count-matches",
        "--glob",
        "*.py",
        "-F",
        *e_flags,
        "--",
        str(root),
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("rg executable not found on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"rg timed out after {timeout_s}s") from exc

    if proc.returncode == 1:
        return []
    if proc.returncode != 0:
        raise RuntimeError(f"rg failed ({proc.returncode}): {proc.stderr.strip()}")

    matches: list[tuple[int, str, Path]] = []
    for line in proc.stdout.splitlines():
        if not line:
            continue
        path_part, sep, count_part = line.rpartition(":")
        if not sep:
            continue
        try:
            count = int(count_part)
        except ValueError:
            continue
        if count <= 0:
            continue
        abs_path = Path(path_part)
        try:
            rel_path = abs_path.resolve().relative_to(root).as_posix()
        except ValueError:
            continue
        try:
            target = validate_repo_path(root, rel_path, allowlisted_paths)
        except PatchError as exc:
            if exc.code == "SECURITY_VIOLATION":
                continue
            raise
        matches.append((count, rel_path, target))

    matches.sort(key=lambda item: (-item[0], item[1]))
    snippets: list[RetrievedSnippet] = []
    for count, rel_path, target in matches:
        if len(snippets) >= top_k:
            break
        lines = _read_utf8_lines(target)
        if not lines:
            continue
        end_line = min(len(lines), _RG_MAX_LINES)
        content = "\n".join(lines[:end_line])
        snippets.append(
            RetrievedSnippet(
                file_path=rel_path,
                start_line=1,
                end_line=end_line,
                symbol_name=PurePosixPath(rel_path).name,
                content=content,
                score=float(count),
                source="git_diff_rg",
                estimated_tokens=len(content) // 4,
            )
        )
    return snippets


def extract_stack_trace_slices(
    repo_root: Path,
    allowlisted_paths: Sequence[str],
    stack_trace_frames: Sequence[StackTraceFrame],
    *,
    context_lines: int = 30,
) -> list[RetrievedSnippet]:
    if not allowlisted_paths or not stack_trace_frames:
        return []
    root = repo_root.resolve()
    file_lines_cache: dict[str, list[str] | None] = {}
    intervals_by_file: dict[str, list[tuple[int, int]]] = {}

    for frame in stack_trace_frames:
        if frame.file_path not in file_lines_cache:
            try:
                target = validate_repo_path(root, frame.file_path, allowlisted_paths)
            except PatchError as exc:
                if exc.code == "SECURITY_VIOLATION":
                    file_lines_cache[frame.file_path] = None
                    continue
                raise
            file_lines_cache[frame.file_path] = _read_utf8_lines(target)
        lines = file_lines_cache[frame.file_path]
        if not lines:
            continue
        start = max(1, frame.line_no - context_lines)
        end = min(len(lines), frame.line_no + context_lines)
        if start > end:
            continue
        intervals_by_file.setdefault(frame.file_path, []).append((start, end))

    snippets: list[RetrievedSnippet] = []
    for file_path in sorted(intervals_by_file):
        lines = file_lines_cache[file_path]
        assert lines is not None
        raw_intervals = sorted(intervals_by_file[file_path])
        merged: list[tuple[int, int]] = [raw_intervals[0]]
        for start, end in raw_intervals[1:]:
            cur_start, cur_end = merged[-1]
            if start <= cur_end + 1:
                merged[-1] = (cur_start, max(cur_end, end))
            else:
                merged.append((start, end))
        symbol_name = PurePosixPath(file_path).name
        for start, end in merged:
            content = "\n".join(lines[start - 1 : end])
            snippets.append(
                RetrievedSnippet(
                    file_path=file_path,
                    start_line=start,
                    end_line=end,
                    symbol_name=symbol_name,
                    content=content,
                    score=1.0,
                    source="stack_trace",
                    estimated_tokens=len(content) // 4,
                )
            )
    return snippets


def assemble_context_snippets(
    anchors: Sequence[RetrievedSnippet],
    ranked: Sequence[RetrievedSnippet],
    *,
    max_tokens: int = _DEFAULT_CONTEXT_TOKENS,
) -> list[RetrievedSnippet]:
    seen: set[tuple[str, int, int]] = set()
    out: list[RetrievedSnippet] = []
    used = 0
    for snippet in (*anchors, *ranked):
        key = (snippet.file_path, snippet.start_line, snippet.end_line)
        if key in seen:
            continue
        tokens = len(snippet.content) // 4
        if used + tokens > max_tokens:
            continue
        seen.add(key)
        out.append(snippet)
        used += tokens
    return out


def rank_unique_files(snippets: Sequence[RetrievedSnippet]) -> list[str]:
    return list(dict.fromkeys(snippet.file_path for snippet in snippets))


async def index_repository(
    pool: AsyncConnectionPool[Any],
    *,
    repo_full_name: str,
    commit_sha: str,
    repo_root: Path,
    allowlisted_paths: Sequence[str],
    embedder: Embedder,
    force: bool = False,
) -> int:
    if not force:
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT EXISTS(SELECT 1 FROM code_chunks "
                    "WHERE repo_full_name = %s AND commit_sha = %s) AS exists",
                    (repo_full_name, commit_sha),
                )
                row = await cur.fetchone()
                if row is not None and bool(row["exists"]):
                    return 0

    chunks = chunk_repository(repo_root, allowlisted_paths)
    if not chunks:
        if force:
            async with pool.connection() as conn:
                async with conn.transaction():
                    async with conn.cursor() as cur:
                        await cur.execute(
                            "DELETE FROM code_chunks WHERE repo_full_name = %s AND commit_sha = %s",
                            (repo_full_name, commit_sha),
                        )
        return 0

    embed_inputs = [
        f"{chunk.file_path}\n{chunk.symbol_name}\n{chunk.identifier_text}\n{chunk.content}"
        for chunk in chunks
    ]
    vectors = await embedder.embed(embed_inputs)
    if len(vectors) != len(chunks):
        raise ValueError(f"expected {len(chunks)} embeddings, got {len(vectors)}")

    rows = [
        (
            uuid.uuid4(),
            repo_full_name,
            commit_sha,
            chunk.file_path,
            chunk.start_line,
            chunk.end_line,
            chunk.symbol_name,
            chunk.chunk_kind,
            chunk.imports_header,
            chunk.enclosing_class,
            chunk.content,
            chunk.identifier_text,
            format_vector(vec),
        )
        for chunk, vec in zip(chunks, vectors, strict=True)
    ]

    async with pool.connection() as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    "DELETE FROM code_chunks WHERE repo_full_name = %s AND commit_sha = %s",
                    (repo_full_name, commit_sha),
                )
                await cur.executemany(_INSERT_CHUNK_SQL, rows)
    return len(rows)


def _tsquery_expr(query: str) -> str | None:
    tokens = list(dict.fromkeys(_TSV_TOKEN_RE.findall(split_identifiers(query).lower())))
    tokens = tokens[:_TSV_MAX_TOKENS]
    if not tokens:
        return None
    return " | ".join(tokens)


def _trgm_query(query: str) -> str | None:
    seen: dict[str, None] = {}
    for raw in _TRGM_TOKEN_RE.findall(query):
        cleaned = raw.lower().strip("._/-")
        if len(cleaned) >= 2:
            seen.setdefault(cleaned, None)
    if not seen:
        return None
    out: list[str] = []
    used = 0
    for token in seen:
        add_len = len(token) if not out else len(token) + 1
        if used + add_len > _TRGM_MAX_CHARS:
            if not out:
                return token[:_TRGM_MAX_CHARS]
            break
        out.append(token)
        used += add_len
    return " ".join(out)


def _rows_to_snippets(
    rows: Sequence[Mapping[str, Any]], source: RetrievalSource
) -> list[RetrievedSnippet]:
    return [
        RetrievedSnippet(
            file_path=row["file_path"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            symbol_name=row["symbol_name"],
            content=row["content"],
            score=float(row["score"]),
            source=source,
            estimated_tokens=len(row["content"]) // 4,
        )
        for row in rows
    ]


def _rrf_fuse(
    ranked_lists: Sequence[Sequence[RetrievedSnippet]],
    *,
    source: RetrievalSource,
    rrf_k: int = 60,
    top_k: int = 8,
) -> list[RetrievedSnippet]:
    if top_k <= 0:
        return []
    scores: dict[tuple[str, int, int], float] = {}
    representatives: dict[tuple[str, int, int], RetrievedSnippet] = {}
    for ranked in ranked_lists:
        seen_in_list: set[tuple[str, int, int]] = set()
        for rank, snippet in enumerate(ranked, start=1):
            key = (snippet.file_path, snippet.start_line, snippet.end_line)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            scores[key] = scores.get(key, 0.0) + (1.0 / (rrf_k + rank))
            representatives.setdefault(key, snippet)

    ordered_keys = sorted(scores, key=lambda key: (-scores[key], key[0], key[1], key[2]))
    return [
        representatives[key].model_copy(update={"score": scores[key], "source": source})
        for key in ordered_keys[:top_k]
    ]


async def query_dense(
    pool: AsyncConnectionPool[Any],
    *,
    repo_full_name: str,
    commit_sha: str,
    query_embedding: Sequence[float],
    limit: int = 20,
) -> list[RetrievedSnippet]:
    if limit <= 0:
        return []
    vec_lit = format_vector(query_embedding)
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT file_path, start_line, end_line, symbol_name, content,
                       (1.0 - (embedding <=> %s::vector)) AS score
                FROM code_chunks
                WHERE repo_full_name = %s AND commit_sha = %s
                ORDER BY embedding <=> %s::vector, file_path ASC, start_line ASC
                LIMIT %s
                """,
                (vec_lit, repo_full_name, commit_sha, vec_lit, limit),
            )
            rows = await cur.fetchall()
    return _rows_to_snippets(rows, "dense")


async def _query_lexical_legs(
    pool: AsyncConnectionPool[Any],
    *,
    repo_full_name: str,
    commit_sha: str,
    query: str,
    limit_tsv: int = 20,
    limit_trgm: int = 15,
) -> list[list[RetrievedSnippet]]:
    tsq = _tsquery_expr(query)
    trgm_q = _trgm_query(query)
    if tsq is None and trgm_q is None:
        return []

    legs: list[list[RetrievedSnippet]] = []
    async with pool.connection() as conn:
        if tsq is not None and limit_tsv > 0:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT file_path, start_line, end_line, symbol_name, content,
                           ts_rank_cd(identifier_tsv, to_tsquery('simple', %s)) AS score
                    FROM code_chunks
                    WHERE repo_full_name = %s
                      AND commit_sha = %s
                      AND identifier_tsv @@ to_tsquery('simple', %s)
                    ORDER BY score DESC, file_path ASC, start_line ASC
                    LIMIT %s
                    """,
                    (tsq, repo_full_name, commit_sha, tsq, limit_tsv),
                )
                legs.append(_rows_to_snippets(await cur.fetchall(), "lexical"))

        if trgm_q is not None and limit_trgm > 0:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        f"SET LOCAL pg_trgm.similarity_threshold = {_TRGM_SIMILARITY_THRESHOLD}"
                    )
                    await cur.execute(
                        """
                        SELECT file_path, start_line, end_line, symbol_name, content,
                               similarity(symbol_name, %s) AS score
                        FROM code_chunks
                        WHERE repo_full_name = %s
                          AND commit_sha = %s
                          AND symbol_name %% %s
                        ORDER BY score DESC, file_path ASC, start_line ASC
                        LIMIT %s
                        """,
                        (trgm_q, repo_full_name, commit_sha, trgm_q, limit_trgm),
                    )
                    legs.append(_rows_to_snippets(await cur.fetchall(), "lexical"))

                    await cur.execute(
                        """
                        SELECT file_path, start_line, end_line, symbol_name, content,
                               similarity(file_path, %s) AS score
                        FROM code_chunks
                        WHERE repo_full_name = %s
                          AND commit_sha = %s
                          AND file_path %% %s
                        ORDER BY score DESC, file_path ASC, start_line ASC
                        LIMIT %s
                        """,
                        (trgm_q, repo_full_name, commit_sha, trgm_q, limit_trgm),
                    )
                    legs.append(_rows_to_snippets(await cur.fetchall(), "lexical"))
    return legs


async def query_lexical(
    pool: AsyncConnectionPool[Any],
    *,
    repo_full_name: str,
    commit_sha: str,
    query: str,
    limit_tsv: int = 20,
    limit_trgm: int = 15,
    rrf_k: int = 60,
    top_k: int = 8,
) -> list[RetrievedSnippet]:
    legs = await _query_lexical_legs(
        pool,
        repo_full_name=repo_full_name,
        commit_sha=commit_sha,
        query=query,
        limit_tsv=limit_tsv,
        limit_trgm=limit_trgm,
    )
    return _rrf_fuse(legs, source="lexical", rrf_k=rrf_k, top_k=top_k)


async def retrieve_hybrid(
    pool: AsyncConnectionPool[Any],
    *,
    repo_full_name: str,
    commit_sha: str,
    query: str,
    query_embedding: Sequence[float],
    rrf_k: int = 60,
    top_k: int = 8,
) -> list[RetrievedSnippet]:
    dense = await query_dense(
        pool,
        repo_full_name=repo_full_name,
        commit_sha=commit_sha,
        query_embedding=query_embedding,
        limit=20,
    )
    lexical_legs = await _query_lexical_legs(
        pool,
        repo_full_name=repo_full_name,
        commit_sha=commit_sha,
        query=query,
        limit_tsv=20,
        limit_trgm=15,
    )
    return _rrf_fuse([dense, *lexical_legs], source="hybrid_rrf", rrf_k=rrf_k, top_k=top_k)
