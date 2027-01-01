import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters, types
from mcp.server.mcpserver.exceptions import ToolError

from zenci.config import Settings
from zenci.db import create_pool, migrate
from zenci.mcp_server import (
    ALLOWED_PYTEST_FLAGS,
    MCPToolCallError,
    _ServerResources,
    build_mcp_child_env,
    call_mcp_tool,
    mcp_stdio_session,
    validate_pytest_args,
)
from zenci.retrieval.index import index_repository
from zenci.sandbox import capture_snapshot

EXPECTED_TOOLS = {
    "retrieve_code_context",
    "read_repo_file",
    "get_commit_diff",
    "run_sandbox_tests",
}


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_AUTHOR_NAME"] = "ZenCI Test"
    env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    env["GIT_COMMITTER_NAME"] = "ZenCI Test"
    env["GIT_COMMITTER_EMAIL"] = "test@example.com"
    env["GIT_AUTHOR_DATE"] = "2026-01-01T00:00:00+00:00"
    env["GIT_COMMITTER_DATE"] = "2026-01-01T00:00:00+00:00"
    return env


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=_git_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_git_repo(root: Path, *, second_commit: bool = True) -> tuple[Path, str]:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-b", "main")
    src = root / "src"
    src.mkdir()
    (src / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    _git(root, "add", ".")
    _git(root, "commit", "-m", "initial")
    if second_commit:
        (src / "calc.py").write_text(
            "def add(a: int, b: int) -> int:\n"
            "    return a - b\n\n"
            "def mul(a: int, b: int) -> int:\n"
            "    return a * b\n",
            encoding="utf-8",
        )
        _git(root, "add", ".")
        _git(root, "commit", "-m", "add mul")
    return root, _git(root, "rev-parse", "HEAD")


def _make_zenci_outer_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="zenci-mcp-test-"))


def _make_sandbox_fixture(outer: Path, *, buggy: bool = True) -> tuple[Path, Path, str]:
    ws = outer / "workspace"
    snap = outer / "snapshot"
    ws.mkdir(parents=True)
    _git(ws, "init", "-b", "main")
    src = ws / "src"
    pub = ws / "tests" / "public"
    src.mkdir(parents=True)
    pub.mkdir(parents=True)
    impl = "return a - b" if buggy else "return a + b"
    (src / "calc.py").write_text(
        f"def add(a: int, b: int) -> int:\n    {impl}\n",
        encoding="utf-8",
    )
    (pub / "test_calc.py").write_text(
        "import pytest\n"
        "from calc import add\n\n"
        "@pytest.mark.parametrize('a,b,expected', [(1, 2, 3)], ids=['case - one'])\n"
        "def test_add(a: int, b: int, expected: int) -> None:\n"
        "    assert add(a, b) == expected\n",
        encoding="utf-8",
    )
    _git(ws, "add", ".")
    _git(ws, "commit", "-m", "fixture")
    capture_snapshot(ws, snap)
    return ws, snap, _git(ws, "rev-parse", "HEAD")


def test_stdio_lists_strictly_four_tools_without_leaking_ctx() -> None:
    async def _run() -> None:
        env = build_mcp_child_env(os.environ)
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "zenci.mcp_server"],
            env=env,
        )
        async with Client(params) as client:
            result = await client.list_tools()
            names = {tool.name for tool in result.tools}
            assert names == EXPECTED_TOOLS
            for tool in result.tools:
                props = (tool.input_schema or {}).get("properties", {})
                assert "ctx" not in props

    asyncio.run(_run())


def test_build_mcp_child_env_allowlist_and_secret_stripping() -> None:
    from zenci.mcp_server import _DENIED_ENV_PREFIXES

    assert "LANGFUSE_" in _DENIED_ENV_PREFIXES
    assert "GITHUB_" in _DENIED_ENV_PREFIXES
    assert "ZENCI_" in _DENIED_ENV_PREFIXES
    source = {
        "PATH": "/usr/bin",
        "HOME": "/home/test",
        "TMPDIR": "/tmp",
        "DOCKER_HOST": "unix:///var/run/docker.sock",
        "DOCKER_CONTEXT": "default",
        "DATABASE_URL": "postgresql://u:p@127.0.0.1:5432/zenci",
        "PYTHONPATH": "/app/src",
        "EMBEDDING_BASE_URL": "https://emb.example/v1",
        "EMBEDDING_API_KEY": "emb-secret",
        "SANDBOX_IMAGE": "zenci-sandbox:py313",
        "LANGGRAPH_STRICT_MSGPACK": "true",
        "TRIAGE_PRIMARY_API_KEY": "triage-secret",
        "TRIAGE_FALLBACK_BASE_URL": "https://triage-fb.example/v1",
        "PATCH_PRIMARY_API_KEY": "patch-secret",
        "PATCH_FALLBACK_EXTRA_HEADERS_JSON": '{"x-k":"v"}',
        "LANGFUSE_PUBLIC_KEY": "pk-lf-1234567890",
        "LANGFUSE_SECRET_KEY": "sk-lf-0987654321",
        "LANGFUSE_BASE_URL": "https://cloud.langfuse.com",
        "LANGFUSE_TRACING_ENABLED": "true",
        "GITHUB_TOKEN": "ghp_secret",
        "GITHUB_WEBHOOK_SECRET": "wh-secret",
        "ZENCI_API_KEY": "api-secret",
        "ZENCI_ALLOWED_REPOS": "acme/demo",
        "POSTGRES_PASSWORD": "pg-secret",
        "UNRELATED_SECRET": "nope",
        "HOME_FUNC": "() { echo pwned; }",
        "EMBEDDING_FUNC": "() { echo pwned; }",
    }
    filtered = build_mcp_child_env(source)
    assert filtered == {
        "PATH": "/usr/bin",
        "HOME": "/home/test",
        "TMPDIR": "/tmp",
        "DOCKER_HOST": "unix:///var/run/docker.sock",
        "DOCKER_CONTEXT": "default",
        "DATABASE_URL": "postgresql://u:p@127.0.0.1:5432/zenci",
        "PYTHONPATH": "/app/src",
        "EMBEDDING_BASE_URL": "https://emb.example/v1",
        "EMBEDDING_API_KEY": "emb-secret",
        "SANDBOX_IMAGE": "zenci-sandbox:py313",
        "LANGGRAPH_STRICT_MSGPACK": "true",
    }


def test_configure_stderr_logging_targets_stderr_only() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import logging; "
                "from zenci.mcp_server import _configure_stderr_logging; "
                "_configure_stderr_logging(); "
                "logging.getLogger('zenci.test').info('hello-stderr')"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == ""
    assert "hello-stderr" in proc.stderr


def test_validate_pytest_args_allowlist_and_rejections() -> None:
    assert validate_pytest_args(None) == ("-q",)
    assert validate_pytest_args([]) == ("-q",)
    for flag in ALLOWED_PYTEST_FLAGS:
        assert validate_pytest_args([flag]) == (flag,)
    valid = [
        "-v",
        "tests/public",
        "tests/public/test_calc.py",
        "tests/public/test_calc.py::TestCalc::test_add[case - one]",
    ]
    assert validate_pytest_args(valid) == tuple(valid)

    bad_cases: list[Any] = [
        ["tests/public_evil/test_x.py"],
        ["tests/hidden/test_x.py"],
        ["tests/public/../hidden/test_x.py"],
        ["tests/public/.hidden.py"],
        ["tests/public/sub/"],
        ["tests/public//test_x.py"],
        ["tests/public/test_x.py::"],
        ["tests/public/test_x.py::test_a::"],
        ["tests/public/test_x.py::::test_a"],
        ["tests/public/test_x.py\x00"],
        ["tests\\public\\test_x.py"],
        ["-p", "no:cacheprovider"],
        ["-o", "addopts="],
        ["-c", "/dev/null"],
        ["--override-ini=addopts="],
        ["--rootdir=/tmp"],
        ["-k", "add"],
        ["-m", "not slow"],
        ["--basetemp=/tmp/x"],
        ["tests/public/test_x.py::test_a[1..2]"],
        [""],
        "",
        b"",
    ]
    for bad in bad_cases:
        with pytest.raises(ToolError, match="pytest|disallowed|invalid"):
            validate_pytest_args(bad)


def test_read_repo_file_valid_empty_out_of_range_and_security_over_stdio(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    (ws / "src").mkdir(parents=True)
    (ws / "tests" / "public").mkdir(parents=True)
    (ws / ".git").mkdir()

    numbered_lines = "\n".join(f"line_{i}" for i in range(1, 210)) + "\n"
    (ws / "src" / "app.py").write_text(numbered_lines, encoding="utf-8")
    (ws / "src" / "empty.py").write_text("", encoding="utf-8")
    (ws / "src" / "binary.py").write_bytes(b"abc\x00def")
    (ws / "src" / "badutf8.py").write_bytes(b"\xff\xfe\xfd")
    (ws / "src" / "conftest.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "src" / "other.py").write_text("secret = 1\n", encoding="utf-8")
    (ws / "src" / ".secret.py").write_text("secret = 2\n", encoding="utf-8")
    (ws / "tests" / "public" / "test_app.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (ws / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (ws / "pyproject.toml").write_text("[project]\n", encoding="utf-8")

    outside = tmp_path / "outside.py"
    outside.write_text("outside = True\n", encoding="utf-8")
    (ws / "src" / "sym.py").symlink_to(outside)

    sym_dir = tmp_path / "sym_dir"
    sym_dir.mkdir()
    (sym_dir / "x.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "src" / "linked_dir").symlink_to(sym_dir)

    allow = [
        "src/app.py",
        "src/empty.py",
        "src/binary.py",
        "src/badutf8.py",
        "src/sym.py",
        "src/linked_dir/*.py",
    ]

    async def _run() -> None:
        async with mcp_stdio_session() as session:
            text = await call_mcp_tool(
                session,
                "read_repo_file",
                {
                    "workspace_path": str(ws),
                    "allowlisted_paths": allow,
                    "file_path": "src/app.py",
                    "start_line": 2,
                    "end_line": 4,
                },
            )
            assert text == "2: line_2\n3: line_3\n4: line_4"

            empty_text = await call_mcp_tool(
                session,
                "read_repo_file",
                {
                    "workspace_path": str(ws),
                    "allowlisted_paths": allow,
                    "file_path": "src/empty.py",
                },
            )
            assert empty_text == ""

            oor_text = await call_mcp_tool(
                session,
                "read_repo_file",
                {
                    "workspace_path": str(ws),
                    "allowlisted_paths": allow,
                    "file_path": "src/app.py",
                    "start_line": 300,
                    "end_line": 310,
                },
            )
            assert oor_text == ""

            max_200 = await call_mcp_tool(
                session,
                "read_repo_file",
                {
                    "workspace_path": str(ws),
                    "allowlisted_paths": allow,
                    "file_path": "src/app.py",
                    "start_line": 1,
                    "end_line": 200,
                },
            )
            assert len(max_200.splitlines()) == 200

            rejected_calls: list[dict[str, Any]] = [
                {"file_path": "src/app.py", "start_line": 1, "end_line": 201},
                {"file_path": "src/app.py", "start_line": 0, "end_line": 10},
                {"file_path": "src/app.py", "start_line": 5, "end_line": 4},
                {"file_path": "src/app.py", "start_line": True, "end_line": 2},
                {"file_path": "src/app.py", "start_line": 1, "end_line": False},
                {"file_path": "src/app.py", "allowlisted_paths": []},
                {"file_path": "src/binary.py"},
                {"file_path": "src/badutf8.py"},
                {"file_path": "../outside.py"},
                {"file_path": str(outside)},
                {"file_path": "tests/public/test_app.py"},
                {"file_path": ".git/config"},
                {"file_path": "src/.secret.py"},
                {"file_path": "src/conftest.py"},
                {"file_path": "pyproject.toml"},
                {"file_path": "src/other.py"},
                {"file_path": "src/sym.py"},
                {"file_path": "src/linked_dir/x.py"},
            ]
            for extra in rejected_calls:
                args = {
                    "workspace_path": str(ws),
                    "allowlisted_paths": allow,
                    **extra,
                }
                with pytest.raises(MCPToolCallError):
                    await call_mcp_tool(session, "read_repo_file", args)

            sym_ws = tmp_path / "sym_ws"
            sym_ws.symlink_to(ws)
            with pytest.raises(MCPToolCallError):
                await call_mcp_tool(
                    session,
                    "read_repo_file",
                    {
                        "workspace_path": str(sym_ws),
                        "allowlisted_paths": allow,
                        "file_path": "src/app.py",
                    },
                )

    asyncio.run(_run())


def test_get_commit_diff_single_commit_and_cap_over_stdio(tmp_path: Path) -> None:
    single_repo, _ = _make_git_repo(tmp_path / "single", second_commit=False)
    big_repo, _ = _make_git_repo(tmp_path / "big", second_commit=True)
    (big_repo / "src" / "big.py").write_text("x = '" + ("A" * 15_000) + "'\n", encoding="utf-8")
    _git(big_repo, "add", ".")
    _git(big_repo, "commit", "-m", "big diff")

    async def _run() -> None:
        async with mcp_stdio_session() as session:
            single_diff = await call_mcp_tool(
                session,
                "get_commit_diff",
                {"workspace_path": str(single_repo)},
            )
            assert single_diff == ""

            capped_diff = await call_mcp_tool(
                session,
                "get_commit_diff",
                {"workspace_path": str(big_repo), "max_bytes": 50_000},
            )
            assert isinstance(capped_diff, str)
            assert "big.py" in capped_diff
            assert len(capped_diff.encode("utf-8")) <= 10_240

            zero_diff = await call_mcp_tool(
                session,
                "get_commit_diff",
                {"workspace_path": str(big_repo), "max_bytes": 0},
            )
            assert zero_diff == ""

            with pytest.raises(MCPToolCallError):
                await call_mcp_tool(
                    session,
                    "get_commit_diff",
                    {"workspace_path": str(big_repo), "max_bytes": -1},
                )

            with pytest.raises(MCPToolCallError):
                await call_mcp_tool(
                    session,
                    "get_commit_diff",
                    {"workspace_path": str(big_repo), "max_bytes": True},
                )

            sym_repo = tmp_path / "sym_repo"
            sym_repo.symlink_to(big_repo)
            with pytest.raises(MCPToolCallError):
                await call_mcp_tool(
                    session,
                    "get_commit_diff",
                    {"workspace_path": str(sym_repo)},
                )

            with pytest.raises(MCPToolCallError):
                await call_mcp_tool(
                    session,
                    "get_commit_diff",
                    {"workspace_path": str(tmp_path / "missing")},
                )

    asyncio.run(_run())


def test_run_sandbox_tests_security_rejections_and_real_sandbox_over_stdio(
    tmp_path: Path,
) -> None:
    outer_buggy = _make_zenci_outer_dir()
    outer_fixed = _make_zenci_outer_dir()
    other_outer = _make_zenci_outer_dir()
    non_zenci_outer = tmp_path / "plain-parent"
    non_zenci_outer.mkdir()
    try:
        ws_buggy, snap_buggy, _ = _make_sandbox_fixture(outer_buggy, buggy=True)
        ws_fixed, snap_fixed, _ = _make_sandbox_fixture(outer_fixed, buggy=False)

        sym_snap = outer_buggy / "sym_snap"
        sym_snap.symlink_to(snap_buggy)
        sym_ws = outer_buggy / "sym_ws"
        sym_ws.symlink_to(ws_buggy)

        plain_ws = non_zenci_outer / "workspace"
        plain_snap = non_zenci_outer / "snapshot"
        plain_ws.mkdir()
        plain_snap.mkdir()

        inside_snap = ws_buggy / "nested_snap"
        inside_snap.mkdir()

        async def _run() -> None:
            async with mcp_stdio_session() as session:
                for bad_suite in ("hidden", "raw", "PUBLIC"):
                    with pytest.raises(MCPToolCallError):
                        await call_mcp_tool(
                            session,
                            "run_sandbox_tests",
                            {
                                "workspace_path": str(ws_buggy),
                                "clean_snapshot_path": str(snap_buggy),
                                "suite_type": bad_suite,
                            },
                        )

                bad_path_pairs = [
                    (ws_buggy, sym_snap),
                    (sym_ws, snap_buggy),
                    (ws_buggy, other_outer),
                    (plain_ws, plain_snap),
                    (ws_buggy, inside_snap),
                ]
                for ws_p, snap_p in bad_path_pairs:
                    with pytest.raises(MCPToolCallError):
                        await call_mcp_tool(
                            session,
                            "run_sandbox_tests",
                            {
                                "workspace_path": str(ws_p),
                                "clean_snapshot_path": str(snap_p),
                            },
                        )

                for bad_args in (
                    ["tests/public_evil/test_x.py"],
                    ["-p", "no:cacheprovider"],
                    ["-o", "addopts="],
                    ["-c", "/dev/null"],
                    ["--override-ini=addopts="],
                    ["--rootdir=/tmp"],
                    ["tests/public/../hidden/test_x.py"],
                    ["tests/public/.hidden.py"],
                    ["tests/public/test_a.py\x00"],
                    ["tests\\public\\test_a.py"],
                ):
                    with pytest.raises(MCPToolCallError):
                        await call_mcp_tool(
                            session,
                            "run_sandbox_tests",
                            {
                                "workspace_path": str(ws_buggy),
                                "clean_snapshot_path": str(snap_buggy),
                                "pytest_args": bad_args,
                            },
                        )

                fail_res = await call_mcp_tool(
                    session,
                    "run_sandbox_tests",
                    {
                        "workspace_path": str(ws_buggy),
                        "clean_snapshot_path": str(snap_buggy),
                        "pytest_args": ["-q", "tests/public/test_calc.py"],
                        "suite_type": "public",
                    },
                )
                assert fail_res["suite_type"] == "public"
                assert fail_res["passed"] is False
                assert fail_res["exit_code"] != 0

                pass_res = await call_mcp_tool(
                    session,
                    "run_sandbox_tests",
                    {
                        "workspace_path": str(ws_fixed),
                        "clean_snapshot_path": str(snap_fixed),
                        "pytest_args": [
                            "-q",
                            "tests/public/test_calc.py::test_add[case - one]",
                        ],
                        "suite_type": "public",
                    },
                )
                assert pass_res["suite_type"] == "public"
                assert pass_res["passed"] is True
                assert pass_res["exit_code"] == 0

        asyncio.run(_run())
    finally:
        shutil.rmtree(outer_buggy, ignore_errors=True)
        shutil.rmtree(outer_fixed, ignore_errors=True)
        shutil.rmtree(other_outer, ignore_errors=True)


def test_call_mcp_tool_error_and_payload_extraction() -> None:
    class _FakeSession:
        def __init__(self, result: types.CallToolResult) -> None:
            self._result = result

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> types.CallToolResult:
            del name, arguments
            return self._result

    async def _run() -> None:
        err_result = types.CallToolResult(
            is_error=True,
            content=[types.TextContent(type="text", text="boom")],
        )
        with pytest.raises(MCPToolCallError, match="boom") as exc_info:
            await call_mcp_tool(_FakeSession(err_result), "read_repo_file", {})  # type: ignore[arg-type]
        assert exc_info.value.tool_name == "read_repo_file"

        wrapped = types.CallToolResult(
            structured_content={"result": [{"a": 1}]},
            content=[types.TextContent(type="text", text='{"a": 1}')],
        )
        assert await call_mcp_tool(_FakeSession(wrapped), "retrieve_code_context") == [{"a": 1}]  # type: ignore[arg-type]

        plain_dict = types.CallToolResult(
            structured_content={"passed": True, "exit_code": 0},
            content=[types.TextContent(type="text", text='{"passed": true}')],
        )
        assert await call_mcp_tool(_FakeSession(plain_dict), "run_sandbox_tests") == {  # type: ignore[arg-type]
            "passed": True,
            "exit_code": 0,
        }

        json_fallback = types.CallToolResult(
            structured_content=None,
            content=[types.TextContent(type="text", text='{"k": 42}')],
        )
        assert await call_mcp_tool(_FakeSession(json_fallback), "t") == {"k": 42}  # type: ignore[arg-type]

        text_fallback = types.CallToolResult(
            structured_content=None,
            content=[types.TextContent(type="text", text="1: hello")],
        )
        assert await call_mcp_tool(_FakeSession(text_fallback), "t") == "1: hello"  # type: ignore[arg-type]

        empty_fallback = types.CallToolResult(
            structured_content=None,
            content=[types.TextContent(type="text", text="")],
        )
        assert await call_mcp_tool(_FakeSession(empty_fallback), "t") == ""  # type: ignore[arg-type]

        empty_err = types.CallToolResult(is_error=True, content=[])
        with pytest.raises(MCPToolCallError, match="MCP tool call failed"):
            await call_mcp_tool(_FakeSession(empty_err), "t")  # type: ignore[arg-type]

        none_fallback = types.CallToolResult(structured_content=None, content=[])
        assert await call_mcp_tool(_FakeSession(none_fallback), "t") is None  # type: ignore[arg-type]

        multi_json = types.CallToolResult(
            structured_content=None,
            content=[
                types.TextContent(type="text", text='{"a": 1}'),
                types.TextContent(type="text", text='{"b": 2}'),
            ],
        )
        assert await call_mcp_tool(_FakeSession(multi_json), "t") == [{"a": 1}, {"b": 2}]  # type: ignore[arg-type]

        multi_mixed = types.CallToolResult(
            structured_content=None,
            content=[
                types.TextContent(type="text", text='{"a": 1}'),
                types.TextContent(type="text", text="plain"),
            ],
        )
        assert await call_mcp_tool(_FakeSession(multi_mixed), "t") == '{"a": 1}\nplain'  # type: ignore[arg-type]

    asyncio.run(_run())


def test_lifespan_resources_lazy_open_and_close_both(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class _FakePool:
        async def open(self, *, wait: bool = False, timeout: float = 0.0) -> None:
            events.append(f"pool.open:{wait}:{timeout}")

        async def close(self) -> None:
            events.append("pool.close")

    class _FakeEmbedder:
        async def aclose(self) -> None:
            events.append("embedder.aclose")
            raise RuntimeError("embedder close boom")

    monkeypatch.setattr("zenci.mcp_server.create_pool", lambda _url: _FakePool())
    monkeypatch.setattr(
        "zenci.mcp_server.OpenAIEmbedder.from_settings",
        lambda _settings: _FakeEmbedder(),
    )

    async def _run() -> None:
        resources = _ServerResources(
            settings=Settings(
                _env_file=None,  # type: ignore[call-arg]
                database_url="postgresql://u:p@127.0.0.1:5432/zenci",
                embedding_model="text-embedding-test",
            )
        )
        _, p1, e1 = await resources.ensure_retrieval_deps()
        _, p2, e2 = await resources.ensure_retrieval_deps()
        assert p1 is p2
        assert e1 is e2
        assert events == ["pool.open:True:5.0"]
        with pytest.raises(RuntimeError, match="embedder close boom"):
            await resources.aclose()
        assert events == ["pool.open:True:5.0", "embedder.aclose", "pool.close"]
        # Second aclose is a no-op and subsequent ensure_retrieval_deps rejects shutdown state.
        await resources.aclose()
        assert events == ["pool.open:True:5.0", "embedder.aclose", "pool.close"]
        with pytest.raises(ToolError, match="shutting down"):
            await resources.ensure_retrieval_deps()

    asyncio.run(_run())


def test_lifespan_resources_cleanup_on_create_pool_and_open_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _make_settings() -> Settings:
        return Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql://u:p@127.0.0.1:5432/zenci",
            embedding_model="text-embedding-test",
        )

    events: list[str] = []

    class _FakeEmbedder:
        async def aclose(self) -> None:
            events.append("embedder.aclose")

    def _boom_create_pool(_url: str) -> Any:
        raise ValueError("bad-conninfo-secret")

    monkeypatch.setattr("zenci.mcp_server.create_pool", _boom_create_pool)
    monkeypatch.setattr(
        "zenci.mcp_server.OpenAIEmbedder.from_settings",
        lambda _settings: _FakeEmbedder(),
    )

    async def _run_create_failure() -> None:
        resources = _ServerResources(settings=_make_settings())
        with pytest.raises(ToolError, match="ValueError") as exc_info:
            await resources.ensure_retrieval_deps()
        assert "bad-conninfo-secret" not in str(exc_info.value)
        assert events == ["embedder.aclose"]

    asyncio.run(_run_create_failure())

    for exc_to_raise in (RuntimeError("db-secret-boom"), asyncio.CancelledError()):
        events.clear()

        class _FailingPool:
            def __init__(self, exc: BaseException) -> None:
                self._exc = exc

            async def open(self, *, wait: bool = False, timeout: float = 0.0) -> None:
                del wait, timeout
                events.append("pool.open")
                raise self._exc

            async def close(self) -> None:
                events.append("pool.close")

        monkeypatch.setattr(
            "zenci.mcp_server.create_pool",
            lambda _url, exc=exc_to_raise: _FailingPool(exc),
        )

        async def _run_open_failure(expected: BaseException = exc_to_raise) -> None:
            resources = _ServerResources(settings=_make_settings())
            if isinstance(expected, asyncio.CancelledError):
                with pytest.raises(asyncio.CancelledError):
                    await resources.ensure_retrieval_deps()
            else:
                with pytest.raises(ToolError, match="RuntimeError") as exc_info:
                    await resources.ensure_retrieval_deps()
                assert "db-secret-boom" not in str(exc_info.value)
            assert events == ["pool.open", "pool.close", "embedder.aclose"]

        asyncio.run(_run_open_failure())


def test_ensure_settings_ignores_dotenv_in_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(
        "DATABASE_URL=postgresql://dotenv:secret@127.0.0.1:5432/zenci\n"
        "EMBEDDING_MODEL=dotenv-embed\n"
        "TRIAGE_PRIMARY_API_KEY=dotenv-triage\n"
        "PATCH_PRIMARY_API_KEY=dotenv-patch\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for key in (
        "DATABASE_URL",
        "EMBEDDING_MODEL",
        "TRIAGE_PRIMARY_API_KEY",
        "PATCH_PRIMARY_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    settings = _ServerResources().ensure_settings()
    assert settings.database_url is None
    assert settings.embedding_model is None
    assert settings.triage_primary_api_key is None
    assert settings.patch_primary_api_key is None


def test_retrieve_code_context_unconfigured_fails_cleanly_over_stdio(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "DATABASE_URL=postgresql://dotenv:secret@127.0.0.1:5432/zenci\n"
        "EMBEDDING_MODEL=dotenv-embed\n"
        "TRIAGE_PRIMARY_API_KEY=dotenv-triage\n"
        "PATCH_PRIMARY_API_KEY=dotenv-patch\n",
        encoding="utf-8",
    )

    async def _run() -> None:
        env = build_mcp_child_env(
            {
                "PATH": os.environ.get("PATH", ""),
                "HOME": os.environ.get("HOME", ""),
                "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
            }
        )
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "zenci.mcp_server"],
            env=env,
            cwd=tmp_path,
        )
        async with Client(params) as session:
            with pytest.raises(MCPToolCallError, match="DATABASE_URL|EMBEDDING_MODEL"):
                await call_mcp_tool(
                    session,
                    "retrieve_code_context",
                    {
                        "repo_full_name": "acme/demo",
                        "commit_sha": "abc123",
                        "query": "add function",
                    },
                )

    asyncio.run(_run())


@pytest.mark.postgres
def test_retrieve_code_context_live_postgres_over_stdio(tmp_path: Path) -> None:
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        pytest.skip("DATABASE_URL is not set")

    def _deterministic_vec(text: str) -> list[float]:
        vec = [0.0] * 1536
        vec[0] = 1.0
        vec[1] = float((len(text) % 10) + 1) * 0.01
        return vec

    class _EmbedHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            inputs = payload.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            data = [
                {"index": idx, "embedding": _deterministic_vec(item)}
                for idx, item in enumerate(inputs)
            ]
            body = json.dumps({"data": data, "usage": {"prompt_tokens": len(inputs) * 4}}).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _EmbedHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        repo_name = f"zenci-mcp-test/{uuid.uuid4().hex[:8]}"
        repo_root, commit_sha = _make_git_repo(tmp_path / "repo", second_commit=False)
        base_url = f"http://127.0.0.1:{port}/v1"

        class _LocalEmbedder:
            async def embed(self, texts: list[str]) -> list[list[float]]:
                return [_deterministic_vec(t) for t in texts]

        async def _run() -> None:
            pool = create_pool(db_url)
            await pool.open(wait=True, timeout=5.0)
            try:
                await migrate(pool)
                inserted = await index_repository(
                    pool,
                    repo_full_name=repo_name,
                    commit_sha=commit_sha,
                    repo_root=repo_root,
                    allowlisted_paths=["src/*.py"],
                    embedder=_LocalEmbedder(),
                    force=True,
                )
                assert inserted >= 1

                child_env = {
                    **os.environ,
                    "DATABASE_URL": db_url,
                    "EMBEDDING_BASE_URL": base_url,
                    "EMBEDDING_API_KEY": "local-test-key",
                    "EMBEDDING_MODEL": "local-test-embed",
                    "EMBEDDING_SEND_DIMENSIONS": "false",
                    "TRIAGE_PRIMARY_API_KEY": "must-be-dropped",
                    "PATCH_PRIMARY_API_KEY": "must-be-dropped",
                    "POSTGRES_PASSWORD": "must-be-dropped",
                }
                async with mcp_stdio_session(env=child_env) as session:
                    snippets = await call_mcp_tool(
                        session,
                        "retrieve_code_context",
                        {
                            "repo_full_name": repo_name,
                            "commit_sha": commit_sha,
                            "query": "add",
                            "top_k": 20,
                        },
                    )
                assert isinstance(snippets, list)
                assert 1 <= len(snippets) <= 8
                assert snippets[0]["file_path"] == "src/calc.py"
                assert snippets[0]["source"] == "hybrid_rrf"
            finally:
                async with pool.connection() as conn:
                    async with conn.cursor() as cur:
                        await cur.execute(
                            "DELETE FROM code_chunks WHERE repo_full_name = %s",
                            (repo_name,),
                        )
                await pool.close()

        asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
