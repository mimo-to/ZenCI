from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
import sys
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters, types
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from psycopg_pool import AsyncConnectionPool
from pydantic import StrictInt

from zenci.config import Settings
from zenci.db import create_pool
from zenci.patcher import PatchError, _read_regular_utf8, validate_repo_path
from zenci.retrieval.index import (
    OpenAIEmbedder,
    retrieve_hybrid,
)
from zenci.retrieval.index import (
    get_commit_diff as _get_commit_diff,
)
from zenci.sandbox import run_in_sandbox

_logger = logging.getLogger(__name__)

_MAX_READ_LINES = 200
_MAX_DIFF_BYTES = 10_240
_MAX_TOP_K = 8
_POOL_OPEN_TIMEOUT_S = 5.0

ALLOWED_PYTEST_FLAGS = frozenset({"-q", "-v", "-vv", "-x", "--tb=short", "--tb=line", "--tb=no"})

_ALLOWED_ENV_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "TMPDIR",
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        "DATABASE_URL",
        "PYTHONPATH",
    }
)
_ALLOWED_ENV_PREFIXES = ("EMBEDDING_", "SANDBOX_", "LANGGRAPH_")
_DENIED_ENV_KEYS = frozenset({"POSTGRES_PASSWORD"})
_DENIED_ENV_PREFIXES = ("TRIAGE_", "PATCH_", "LANGFUSE_", "GITHUB_", "ZENCI_")


class MCPToolCallError(RuntimeError):
    def __init__(self, tool_name: str, message: str) -> None:
        super().__init__(f"MCP tool {tool_name!r} failed: {message}")
        self.tool_name = tool_name
        self.message = message


def _configure_stderr_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


def build_mcp_child_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if env is None else env
    filtered: dict[str, str] = {}
    for key, value in source.items():
        if key in _DENIED_ENV_KEYS or key.startswith(_DENIED_ENV_PREFIXES):
            continue
        if key not in _ALLOWED_ENV_KEYS and not key.startswith(_ALLOWED_ENV_PREFIXES):
            continue
        if not isinstance(value, str) or value.startswith("()"):
            continue
        filtered[key] = value
    return filtered


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"{name} must be an integer, not {type(value).__name__}")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ToolError(f"{name} must be a non-empty string without NUL bytes")
    return value


def _require_non_symlink_dir(raw_path: str, name: str) -> Path:
    _require_non_empty_str(raw_path, name)
    path = Path(raw_path)
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise ToolError(f"{name} is not accessible: {raw_path!r}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ToolError(f"{name} must not be a symlink: {raw_path!r}")
    if not stat.S_ISDIR(st.st_mode):
        raise ToolError(f"{name} must be an existing directory: {raw_path!r}")
    return path


def validate_pytest_args(pytest_args: Sequence[str] | None) -> tuple[str, ...]:
    if isinstance(pytest_args, (str, bytes)):
        raise ToolError("pytest_args must be a list of strings")
    if not pytest_args:
        return ("-q",)

    validated: list[str] = []
    for arg in pytest_args:
        if not isinstance(arg, str) or not arg:
            raise ToolError(f"invalid pytest arg: {arg!r}")
        if "\x00" in arg or "\\" in arg or ".." in arg:
            raise ToolError(f"disallowed characters in pytest arg: {arg!r}")
        if arg in ALLOWED_PYTEST_FLAGS:
            validated.append(arg)
            continue
        if arg.startswith("-"):
            raise ToolError(f"disallowed pytest flag: {arg!r}")

        path_part, sep, node_part = arg.partition("::")
        if path_part != "tests/public" and not path_part.startswith("tests/public/"):
            raise ToolError(f"pytest target must be under tests/public/: {arg!r}")
        for seg in path_part.split("/"):
            if not seg or seg.startswith("."):
                raise ToolError(f"disallowed path segment {seg!r} in pytest arg: {arg!r}")
        if sep and (not node_part or node_part.startswith("::") or node_part.endswith("::")):
            raise ToolError(f"invalid pytest node id: {arg!r}")
        validated.append(arg)
    return tuple(validated)


def _validate_sandbox_paths(workspace_path: str, clean_snapshot_path: str) -> tuple[Path, Path]:
    ws_path = _require_non_symlink_dir(workspace_path, "workspace_path")
    snap_path = _require_non_symlink_dir(clean_snapshot_path, "clean_snapshot_path")
    ws_resolved = ws_path.resolve()
    snap_resolved = snap_path.resolve()
    if snap_resolved.is_relative_to(ws_resolved) or ws_resolved.is_relative_to(snap_resolved):
        raise ToolError("clean_snapshot_path must be strictly disjoint from workspace_path")
    if snap_resolved.parent != ws_resolved.parent:
        raise ToolError("clean_snapshot_path must share the same parent directory as workspace")
    if not ws_resolved.parent.name.startswith("zenci-"):
        raise ToolError("workspace_path and clean_snapshot_path must live under a zenci-* temp dir")
    return ws_resolved, snap_resolved


@dataclass
class _ServerResources:
    settings: Settings | None = None
    pool: AsyncConnectionPool[Any] | None = None
    embedder: OpenAIEmbedder | None = None
    _closed: bool = False
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def ensure_settings(self) -> Settings:
        if self.settings is None:
            # Never load .env from CWD inside the stdio subprocess; rely solely on allowlisted env.
            self.settings = Settings(_env_file=None)  # type: ignore[call-arg]
        return self.settings

    async def ensure_retrieval_deps(self) -> tuple[Settings, AsyncConnectionPool[Any], Any]:
        async with self._lock:
            if self._closed:
                raise ToolError("server is shutting down")
            settings = self.ensure_settings()
            if self.pool is not None and self.embedder is not None:
                return settings, self.pool, self.embedder

            if not settings.database_url:
                raise ToolError("DATABASE_URL is required for retrieve_code_context")
            if not settings.embedding_model:
                raise ToolError("EMBEDDING_MODEL is required for retrieve_code_context")

            try:
                embedder = OpenAIEmbedder.from_settings(settings)
            except ValueError as exc:
                raise ToolError(f"invalid embedding configuration: {exc}") from exc

            pool: AsyncConnectionPool[Any] | None = None
            try:
                pool = create_pool(settings.database_url)
                await pool.open(wait=True, timeout=_POOL_OPEN_TIMEOUT_S)
            except BaseException as exc:
                first_err: BaseException | None = None
                if pool is not None:
                    try:
                        await pool.close()
                    except BaseException as close_exc:
                        first_err = close_exc
                try:
                    await embedder.aclose()
                except BaseException as close_exc:
                    if first_err is None:
                        first_err = close_exc
                if isinstance(exc, Exception):
                    raise ToolError(
                        f"failed to open PostgreSQL pool ({type(exc).__name__})"
                    ) from exc
                raise

            self.pool = pool
            self.embedder = embedder
            return settings, pool, embedder

    async def aclose(self) -> None:
        async with self._lock:
            self._closed = True
            embedder, self.embedder = self.embedder, None
            pool, self.pool = self.pool, None
        first_err: BaseException | None = None
        if embedder is not None:
            try:
                await embedder.aclose()
            except BaseException as exc:
                first_err = exc
        if pool is not None:
            try:
                await pool.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err


@asynccontextmanager
async def _server_lifespan(_server: MCPServer[_ServerResources]) -> AsyncIterator[_ServerResources]:
    resources = _ServerResources()
    try:
        yield resources
    finally:
        await resources.aclose()


def create_mcp_server() -> MCPServer[_ServerResources]:
    server: MCPServer[_ServerResources] = MCPServer(
        "zenci",
        lifespan=_server_lifespan,
        log_level=None,
    )

    @server.tool()
    async def retrieve_code_context(
        repo_full_name: str,
        commit_sha: str,
        query: str,
        ctx: Context[_ServerResources, Any],
        top_k: StrictInt = _MAX_TOP_K,
    ) -> list[dict[str, Any]]:
        """Read-only hybrid code retrieval against already-indexed code_chunks."""
        repo = _require_non_empty_str(repo_full_name, "repo_full_name")
        sha = _require_non_empty_str(commit_sha, "commit_sha")
        query_text = _require_non_empty_str(query, "query")
        k = max(1, min(_MAX_TOP_K, _require_int(top_k, "top_k")))

        resources = ctx.request_context.lifespan_context
        settings, pool, embedder = await resources.ensure_retrieval_deps()
        try:
            vectors = await embedder.embed([query_text])
            if not vectors:
                raise ToolError("embedder returned no vector for query")
            snippets = await retrieve_hybrid(
                pool,
                repo_full_name=repo,
                commit_sha=sha,
                query=query_text,
                query_embedding=vectors[0],
                rrf_k=settings.retrieval_rrf_k,
                top_k=k,
            )
        except ToolError:
            raise
        except Exception as exc:
            _logger.warning(
                "retrieve_code_context failed for %s@%s (%s)", repo, sha, type(exc).__name__
            )
            raise ToolError(f"retrieve_code_context failed ({type(exc).__name__})") from exc
        return [snippet.model_dump(mode="json") for snippet in snippets]

    @server.tool()
    def read_repo_file(
        workspace_path: str,
        allowlisted_paths: list[str],
        file_path: str,
        start_line: StrictInt = 1,
        end_line: StrictInt = _MAX_READ_LINES,
    ) -> str:
        """Read up to 200 line-numbered lines from an allowlisted source file."""
        start = _require_int(start_line, "start_line")
        end = _require_int(end_line, "end_line")
        if start < 1:
            raise ToolError("start_line must be >= 1")
        if end < start:
            raise ToolError("end_line must be >= start_line")
        if end - start + 1 > _MAX_READ_LINES:
            raise ToolError(f"line range must not exceed {_MAX_READ_LINES} lines")
        if not allowlisted_paths or any(
            not isinstance(p, str) or not p.strip() for p in allowlisted_paths
        ):
            raise ToolError("allowlisted_paths must contain non-empty glob patterns")

        ws_path = _require_non_symlink_dir(workspace_path, "workspace_path")
        try:
            target = validate_repo_path(ws_path, file_path, allowlisted_paths)
            _, _, text = _read_regular_utf8(target, file_path)
        except PatchError as exc:
            raise ToolError(f"{exc.code}: {exc.message}") from exc

        if not text:
            return ""
        lines = text.removesuffix("\n").split("\n")
        if start > len(lines):
            return ""
        return "\n".join(
            f"{line_no}: {line}" for line_no, line in enumerate(lines[start - 1 : end], start=start)
        )

    @server.tool()
    def get_commit_diff(workspace_path: str, max_bytes: StrictInt = _MAX_DIFF_BYTES) -> str:
        """Return the bounded HEAD~1..HEAD commit diff for a workspace."""
        limit = _require_int(max_bytes, "max_bytes")
        if limit < 0:
            raise ToolError("max_bytes must be >= 0")
        ws_path = _require_non_symlink_dir(workspace_path, "workspace_path")
        clamped = min(_MAX_DIFF_BYTES, limit)
        try:
            return _get_commit_diff(ws_path, max_bytes=clamped)
        except RuntimeError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool()
    async def run_sandbox_tests(
        workspace_path: str,
        clean_snapshot_path: str,
        ctx: Context[_ServerResources, Any],
        pytest_args: list[str] | None = None,
        suite_type: str = "public",
    ) -> dict[str, Any]:
        """Run allowlisted public pytest targets inside the hardened Docker sandbox."""
        if suite_type != "public":
            raise ToolError(f"only suite_type='public' is permitted, got {suite_type!r}")
        ws_resolved, snap_resolved = _validate_sandbox_paths(workspace_path, clean_snapshot_path)
        validated_args = validate_pytest_args(pytest_args)

        resources = ctx.request_context.lifespan_context
        settings = resources.ensure_settings()
        try:
            result = await asyncio.to_thread(
                run_in_sandbox,
                ws_resolved,
                snap_resolved,
                settings=settings,
                suite_type="public",
                pytest_args=validated_args,
            )
        except (ValueError, RuntimeError) as exc:
            _logger.warning("run_sandbox_tests failed: %s", exc)
            raise ToolError(f"run_sandbox_tests failed: {exc}") from exc
        return result.model_dump(mode="json")

    return server


mcp = create_mcp_server()


@asynccontextmanager
async def mcp_stdio_session(env: Mapping[str, str] | None = None) -> AsyncIterator[Client]:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "zenci.mcp_server"],
        env=build_mcp_child_env(env),
    )
    async with Client(params) as client:
        yield client


def _extract_text_blocks(content: Sequence[Any]) -> list[str]:
    return [block.text for block in content if isinstance(block, types.TextContent)]


async def call_mcp_tool(
    session: Client,
    name: str,
    arguments: dict[str, Any] | None = None,
) -> Any:
    result = await session.call_tool(name, arguments or {})
    texts = _extract_text_blocks(result.content)
    if result.is_error:
        message = "\n".join(t for t in texts if t).strip() or "MCP tool call failed"
        raise MCPToolCallError(name, message)
    if result.structured_content is not None:
        structured = result.structured_content
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            return structured["result"]
        return structured
    if not texts:
        return None
    if len(texts) == 1:
        raw = texts[0]
        if not raw:
            return ""
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    parsed_items: list[Any] = []
    for raw in texts:
        try:
            parsed_items.append(json.loads(raw))
        except json.JSONDecodeError:
            return "\n".join(texts)
    return parsed_items


def main() -> None:
    _configure_stderr_logging()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
