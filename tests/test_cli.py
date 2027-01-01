from __future__ import annotations

import json
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
import openai
import pytest
import yaml
from langgraph.checkpoint.memory import InMemorySaver

import zenci.cli as cli
from zenci.config import Settings
from zenci.db import DbHealth
from zenci.llm.router import RouterError
from zenci.schemas import (
    CallRecord,
    DiagnosisResult,
    PatchProposal,
    RunCostLedger,
    SandboxRunResult,
)


class _FakeEmbedder:
    def __init__(self, result: list[list[float]] | Exception) -> None:
        self._result = result
        self.calls: list[list[str]] = []
        self.closed = False

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if isinstance(self._result, Exception):
            raise self._result
        return self._result

    async def aclose(self) -> None:
        self.closed = True


class _FakeRouter:
    def __init__(self, error: Exception | None = None, *, fallback_used: bool = False) -> None:
        self._error = error
        self._fallback_used = fallback_used
        self.calls: list[tuple[str, str]] = []
        self.closed = False

    async def complete_structured(
        self,
        tier: str,
        node: str,
        messages: Any,
        response_model: Any,
        ledger: RunCostLedger,
    ) -> Any:
        del messages
        self.calls.append((tier, node))
        if self._error is not None:
            raise self._error
        ledger.call_records.append(
            CallRecord(
                node=node,
                tier=tier,  # type: ignore[arg-type]
                model=f"{tier}-model",
                base_url="https://llm.example.com/v1",
                input_tokens=10,
                output_tokens=5,
                actual_cost_usd=0.0,
                estimated_paid_equiv_usd=0.0001,
                latency_ms=12,
                rate_limit_wait_ms=0,
                fallback_used=self._fallback_used,
            )
        )
        ledger.total_input_tokens += 10
        ledger.total_output_tokens += 5
        return response_model(ok=True)

    async def aclose(self) -> None:
        self.closed = True


class _FakePool:
    def __init__(self) -> None:
        self.opened = False
        self.closed = False

    async def open(self, *, wait: bool = False, timeout: float = 30.0) -> None:
        del wait, timeout
        self.opened = True

    async def close(self) -> None:
        self.closed = True

    @asynccontextmanager
    async def connection(self) -> Any:
        raise AssertionError("smoke-test should delegate DB checks to verify_db_ready")
        yield  # pragma: no cover


def test_cli_import_has_no_network_or_db_side_effects() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import socket, sys\n"
                "def _no_net(*a, **k):\n"
                "    raise AssertionError('net')\n"
                "socket.create_connection = _no_net\n"
                "import zenci.cli\n"
                "assert 'zenci.cli' in sys.modules\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_smoke_test_all_success_read_only_db_and_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = Settings(
        database_url="postgresql://zenci:super-db-pass@127.0.0.1:5432/zenci",
        embedding_api_key="sk-secret-key-1234567890",
        embedding_model="text-embedding-3-small",
        embedding_extra_headers_json='{"X-Custom": "hdr-secret-value"}',
        triage_primary_base_url="https://llm.example.com/v1",
        triage_primary_api_key="triage-secret-key-1234",
        triage_primary_model="triage-model",
        patch_primary_base_url="https://llm.example.com/v1",
        patch_primary_api_key="patch-secret-key-5678",
        patch_primary_model="patch-model",
    )
    fake_pool = _FakePool()
    fake_emb = _FakeEmbedder([[0.01] * 1536])
    fake_router = _FakeRouter()
    calls: list[str] = []

    async def _fake_verify(pool: Any) -> DbHealth:
        assert pool is fake_pool
        calls.append("verify_db_ready")
        return DbHealth(
            pgvector_version="1.0.0",
            pg_trgm_installed=True,
            embedding_type="vector(1536)",
            trgm_index_columns=("file_path", "symbol_name"),
        )

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_pool", lambda *_a, **_k: fake_pool)
    monkeypatch.setattr(cli, "verify_db_ready", _fake_verify)
    monkeypatch.setattr(cli.OpenAIEmbedder, "from_settings", lambda _s: fake_emb)
    monkeypatch.setattr(cli.ModelRouter, "from_settings", lambda _s: fake_router)

    rc = cli.main(["smoke-test", "--target", "all", "--json"])
    assert rc == 0
    assert calls == ["verify_db_ready"]
    assert fake_pool.opened and fake_pool.closed
    assert fake_emb.closed
    assert fake_router.closed
    assert ("triage", "smoke_triage") in fake_router.calls
    assert ("patch", "smoke_patch") in fake_router.calls

    raw_out = capsys.readouterr().out
    assert "super-db-pass" not in raw_out
    assert "sk-secret-key-1234567890" not in raw_out
    assert "hdr-secret-value" not in raw_out
    assert "triage-secret-key-1234" not in raw_out
    assert "patch-secret-key-5678" not in raw_out
    payload = json.loads(raw_out)
    assert payload["ok"] is True
    assert payload["checks"]["db"]["pgvector_version"] == "1.0.0"
    assert payload["checks"]["embeddings"]["dim"] == 1536
    assert payload["checks"]["embeddings"]["latency_ms"] >= 0.0
    assert payload["checks"]["triage"]["model"] == "triage-model"
    assert payload["checks"]["patch"]["model"] == "patch-model"


def test_smoke_test_db_only_never_calls_migrate_or_embedder(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = Settings(database_url="postgresql://u:pw@127.0.0.1:5432/zenci")
    fake_pool = _FakePool()

    async def _fake_verify(_pool: Any) -> DbHealth:
        return DbHealth("1.0.0", True, "vector(1536)", ("file_path", "symbol_name"))

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_pool", lambda *_a, **_k: fake_pool)
    monkeypatch.setattr(cli, "verify_db_ready", _fake_verify)
    monkeypatch.setattr(
        cli.OpenAIEmbedder,
        "from_settings",
        lambda _s: (_ for _ in ()).throw(AssertionError("embedder must not run for --target db")),
    )
    assert not hasattr(cli, "migrate")

    rc = cli.main(["smoke-test", "--target", "db"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "db: ok" in captured.err


def test_smoke_test_scrubs_secrets_on_stderr_and_json_and_hints_on_auth(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_key = "sk-live-secret-abcdef123456"
    db_pass = "db%2Fsecret%21pass"
    raw_db_pass = "db/secret!pass"
    hdr_secret = "tenant-top-secret-token"
    settings = Settings(
        database_url=f"postgresql://zenci:{db_pass}@127.0.0.1:5432/zenci",
        embedding_api_key=secret_key,
        embedding_model="text-embedding-3-small",
        embedding_extra_headers_json=json.dumps({"Authorization": f"Bearer {hdr_secret}"}),
    )
    req = httpx2.Request("POST", "https://api.example.com/v1/embeddings")
    resp = httpx2.Response(401, request=req)
    auth_err = openai.APIStatusError(
        f"auth failed key={secret_key} Bearer another-bearer-tok "
        f"sk-other1234567890 pwd={raw_db_pass} hdr={hdr_secret}",
        response=resp,
        body=None,
    )
    fake_emb = _FakeEmbedder(auth_err)

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli.OpenAIEmbedder, "from_settings", lambda _s: fake_emb)

    for use_json in (False, True):
        args = ["smoke-test", "--target", "embeddings"] + (["--json"] if use_json else [])
        rc = cli.main(args)
        assert rc == 1
        captured = capsys.readouterr()
        combined = captured.out + captured.err
        for secret in (
            secret_key,
            db_pass,
            raw_db_pass,
            hdr_secret,
            "another-bearer-tok",
            "sk-other1234567890",
        ):
            assert secret not in combined
        assert "[REDACTED]" in combined
        if use_json:
            payload = json.loads(captured.out)
            assert payload["ok"] is False
            assert "EMBEDDING_API_KEY" in payload["checks"]["embeddings"]["error"]
        else:
            assert "EMBEDDING_API_KEY" in captured.err


def test_smoke_test_missing_config_and_bad_dim_exit_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=None,
        embedding_base_url=None,
        embedding_api_key=None,
        embedding_model=None,
    )
    monkeypatch.setattr(cli, "load_settings", lambda: empty_settings)
    rc = cli.main(["smoke-test", "--target", "all", "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["checks"]["db"]["ok"] is False
    assert payload["checks"]["embeddings"]["ok"] is False
    assert payload["checks"]["triage"]["ok"] is False
    assert payload["checks"]["patch"]["ok"] is False

    settings = Settings(
        embedding_api_key="sk-ok-12345678",
        embedding_model="m",
    )
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(
        cli.OpenAIEmbedder, "from_settings", lambda _s: _FakeEmbedder([[0.1] * 512])
    )
    rc2 = cli.main(["smoke-test", "--target", "embeddings", "--json"])
    assert rc2 == 1
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["ok"] is False
    assert "1536" in payload2["checks"]["embeddings"]["error"]


def test_collect_secrets_handles_libpq_conninfo_and_skips_short_headers() -> None:
    settings = Settings(
        database_url="host=127.0.0.1 dbname=zenci user=zenci password=libpq-secret-pw",
        embedding_extra_headers_json='{"X-Version": "1", "X-Token": "long-secret-token"}',
    )
    secrets = cli._collect_secrets(settings)
    assert "libpq-secret-pw" in secrets
    assert "long-secret-token" in secrets
    assert "1" not in secrets
    assert cli._redact("HTTP 401 pw=libpq-secret-pw tok=long-secret-token", secrets) == (
        "HTTP 401 pw=[REDACTED] tok=[REDACTED]"
    )


def test_smoke_test_triage_and_patch_scrub_llm_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        triage_primary_base_url="https://llm.example.com/v1",
        triage_primary_api_key="triage-primary-secret",
        triage_primary_model="triage-m",
        triage_primary_extra_headers_json='{"X-Triage": "triage-hdr-secret"}',
        triage_fallback_api_key="triage-fallback-secret",
        triage_fallback_extra_headers_json='{"Authorization": "Bearer triage-fb-bearer"}',
        patch_primary_base_url="https://llm.example.com/v1",
        patch_primary_api_key="patch-primary-secret",
        patch_primary_model="patch-m",
        patch_primary_extra_headers_json='{"X-Patch": "patch-hdr-secret"}',
        patch_fallback_api_key="patch-fallback-secret",
        patch_fallback_extra_headers_json='{"Authorization": "Bearer patch-fb-bearer"}',
    )
    secrets = cli._collect_secrets(settings)
    all_secrets = (
        "triage-primary-secret",
        "triage-hdr-secret",
        "triage-fallback-secret",
        "triage-fb-bearer",
        "patch-primary-secret",
        "patch-hdr-secret",
        "patch-fallback-secret",
        "patch-fb-bearer",
    )
    for expected in all_secrets:
        assert expected in secrets

    err = RouterError("HTTP 401 " + " ".join(all_secrets))
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli.ModelRouter, "from_settings", lambda _s: _FakeRouter(error=err))

    for target in ("triage", "patch"):
        for use_json in (False, True):
            args = ["smoke-test", "--target", target] + (["--json"] if use_json else [])
            rc = cli.main(args)
            assert rc == 1
            captured = capsys.readouterr()
            combined = captured.out + captured.err
            for secret in all_secrets:
                assert secret not in combined
            assert "[REDACTED]" in combined
            assert f"{target.upper()}_PRIMARY_API_KEY" in combined


def _write_cli_task(bench_dir: Path, task_id: str, *, split: str = "dev") -> Path:
    task_dir = bench_dir / split / task_id
    (task_dir / "repo" / "src").mkdir(parents=True)
    (task_dir / "repo" / "tests" / "public").mkdir(parents=True)
    (task_dir / "hidden_tests").mkdir(parents=True)
    (task_dir / "repo" / "src" / "app.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8"
    )
    (task_dir / "repo" / "tests" / "public" / "test_app.py").write_text(
        "from src.app import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    (task_dir / "hidden_tests" / "test_hidden.py").write_text(
        "from src.app import add\n\ndef test_hidden():\n    assert add(10, 5) == 15\n",
        encoding="utf-8",
    )
    (task_dir / "ci_failure.log").write_text(
        "FAILED tests/public/test_app.py::test_add - AssertionError: -1 != 5\n",
        encoding="utf-8",
    )
    (task_dir / "oracle_patch.json").write_text(
        json.dumps(
            {
                "edits": [
                    {
                        "file_path": "src/app.py",
                        "search_block": "    return a - b",
                        "replace_block": "    return a + b",
                        "rationale": "Fix subtraction bug to addition.",
                    }
                ],
                "fix_summary": "Replace subtraction with addition in add().",
                "attempt_number": 1,
            }
        ),
        encoding="utf-8",
    )
    (task_dir / "task.yaml").write_text(
        yaml.safe_dump(
            {
                "task_id": task_id,
                "split": split,
                "category": "logic",
                "expected_outcome": "fix",
                "failing_test_args": ["tests/public/test_app.py", "-q"],
                "allowlisted_paths": ["src/**/*.py"],
                "golden_files": ["src/app.py"],
                "forbidden_patterns": [],
                "description": "CLI test task",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return task_dir


class _FakeWorkflowRouter:
    async def complete_structured(
        self,
        tier: str,
        node: str,
        messages: Any,
        response_model: Any,
        ledger: RunCostLedger,
    ) -> Any:
        del node, messages
        ledger.total_input_tokens += 10
        ledger.total_output_tokens += 5
        if tier == "triage":
            return DiagnosisResult(
                root_cause_summary="add() subtracts b instead of adding b in src/app.py.",
                suspected_files=["src/app.py"],
                evidence_citations=["src/app.py:1-2"],
                confidence=0.95,
                should_abstain=False,
            )
        return PatchProposal(
            edits=[
                {
                    "file_path": "src/app.py",
                    "search_block": "    return a - b",
                    "replace_block": "    return a + b",
                    "rationale": "Change subtraction operator to addition.",
                }
            ],
            fix_summary="Fix add() to return a + b instead of a - b.",
            attempt_number=1,
        )

    async def aclose(self) -> None:
        return None


class _FakeCheckpointer(InMemorySaver):
    async def setup(self) -> None:
        return None


def test_cli_run_approve_reject_require_runtime_env(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("LANGGRAPH_STRICT_MSGPACK", raising=False)
    monkeypatch.delenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", raising=False)
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda: (_ for _ in ()).throw(AssertionError("must fail before load_settings()")),
    )
    tid = str(uuid.uuid4())
    for argv in (["run", "--task", "t1"], ["approve", tid], ["reject", tid], ["serve"]):
        rc = cli.main(argv)
        assert rc == 1
        err = capsys.readouterr().err
        assert "LANGGRAPH_STRICT_MSGPACK" in err


def test_cli_serve_invokes_uvicorn_with_graceful_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn

    import zenci.api.app as api_app_mod
    import zenci.config as config_mod

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "25")

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://zenci:pw@127.0.0.1:5432/zenci",
        zenci_api_key="k" * 20,
        github_webhook_secret="s" * 20,
        zenci_allowed_repos="acme/demo",
        zenci_pr_mode="dry-run",
        zenci_shutdown_timeout_s=12.4,
        embedding_api_key="sk-emb-12345678",
        embedding_model="emb-m",
        triage_primary_base_url="https://llm.example.com/v1",
        triage_primary_api_key="sk-triage-1234",
        triage_primary_model="triage-m",
        patch_primary_base_url="https://llm.example.com/v1",
        patch_primary_api_key="sk-patch-5678",
        patch_primary_model="patch-m",
    )
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    validated: list[bool] = []
    monkeypatch.setattr(config_mod, "validate_serve_config", lambda _s: validated.append(True))
    sentinel_app = object()
    monkeypatch.setattr(api_app_mod, "create_app", lambda _s: sentinel_app)
    captured: dict[str, Any] = {}

    class _FakeServer:
        def __init__(self, config: Any) -> None:
            captured["config"] = config

        def run(self) -> None:
            captured["ran"] = True

    monkeypatch.setattr(uvicorn, "Server", _FakeServer)
    rc = cli.main(["serve", "--host", "0.0.0.0", "--port", "9001"])
    assert rc == 0
    assert validated == [True]
    assert captured["ran"] is True
    assert captured["config"].app is sentinel_app
    assert captured["config"].host == "0.0.0.0"
    assert captured["config"].port == 9001
    assert captured["config"].timeout_graceful_shutdown == 13


def test_cli_run_pauses_hitl_then_approve_and_reject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import zenci.db as db_mod
    import zenci.graph.workflow as workflow_mod
    import zenci.mcp_server as mcp_mod

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "25")

    bench_dir = tmp_path / "benchmarks"
    _write_cli_task(bench_dir, "cli_task")
    dry_run_dir = tmp_path / "dry-run"
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://zenci:pw@127.0.0.1:5432/zenci",
        embedding_api_key="sk-emb-12345678",
        embedding_model="emb-m",
        triage_primary_base_url="https://llm.example.com/v1",
        triage_primary_api_key="sk-triage-1234",
        triage_primary_model="triage-m",
        patch_primary_base_url="https://llm.example.com/v1",
        patch_primary_api_key="sk-patch-5678",
        patch_primary_model="patch-m",
        benchmarks_dir=bench_dir,
        dry_run_output_dir=dry_run_dir,
    )
    checkpointer = _FakeCheckpointer()
    fake_pool = _FakePool()
    fake_emb = _FakeEmbedder([[0.0] * 1536])

    async def _noop_migrate(_pool: Any) -> None:
        return None

    async def _noop_index(*_a: Any, **_k: Any) -> int:
        return 0

    @asynccontextmanager
    async def _fake_mcp_session(*_a: Any, **_k: Any) -> Any:
        yield object()

    async def _fake_call_mcp(_session: Any, name: str, _args: dict[str, Any]) -> Any:
        if name == "retrieve_code_context":
            return []
        if name == "run_sandbox_tests":
            return SandboxRunResult(
                passed=True,
                exit_code=0,
                suite_type="public",
                stdout_tail="1 passed",
                stderr_tail="",
                boot_ms=25,
                execution_ms=10,
            ).model_dump(mode="json")
        raise AssertionError(f"unexpected tool {name}")

    import langgraph.checkpoint.postgres.aio as pg_ckpt

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_pool", lambda *_a, **_k: fake_pool)
    monkeypatch.setattr(db_mod, "migrate", _noop_migrate)
    monkeypatch.setattr(pg_ckpt, "AsyncPostgresSaver", lambda *_a, **_k: checkpointer)
    monkeypatch.setattr(cli.OpenAIEmbedder, "from_settings", lambda _s: fake_emb)
    monkeypatch.setattr(cli.ModelRouter, "from_settings", lambda _s: _FakeWorkflowRouter())
    monkeypatch.setattr(workflow_mod, "index_repository", _noop_index)
    monkeypatch.setattr(mcp_mod, "mcp_stdio_session", _fake_mcp_session)
    monkeypatch.setattr(workflow_mod, "call_mcp_tool", _fake_call_mcp)

    tid_approve = str(uuid.uuid4())
    rc_run = cli.main(["run", "--task", "cli_task", "--thread-id", tid_approve])
    assert rc_run == 0
    assert fake_pool.closed and fake_emb.closed
    out_run = capsys.readouterr().out
    assert "paused_hitl" in out_run
    assert tid_approve in out_run
    for secret in ("sk-emb-12345678", "sk-triage-1234", "sk-patch-5678"):
        assert secret not in out_run

    rc_approve = cli.main(
        ["approve", tid_approve, "--reviewer", "alice", "--comment", "looks clean"]
    )
    assert rc_approve == 0
    out_approve = capsys.readouterr().out
    assert "DRY_RUN_PR_WRITTEN" in out_approve
    for secret in ("sk-emb-12345678", "sk-triage-1234", "sk-patch-5678"):
        assert secret not in out_approve
    artifact_dir = dry_run_dir / tid_approve[:8]
    assert (artifact_dir / "branch.txt").read_text(encoding="utf-8").strip() == (
        f"zenci/{tid_approve[:8]}"
    )
    assert (artifact_dir / "patch.diff").exists()
    assert (artifact_dir / "pr_body.md").exists()
    meta = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["reviewer_id"] == "alice"
    assert meta["comment"] == "looks clean"

    tid_reject = str(uuid.uuid4())
    assert cli.main(["run", "--task", "cli_task", "--thread-id", tid_reject]) == 0
    capsys.readouterr()
    assert cli.main(["reject", tid_reject, "--reviewer", "bob", "--comment", "nope"]) == 0
    out_reject = capsys.readouterr().out
    assert "REJECTED_BY_HUMAN" in out_reject
    assert not (dry_run_dir / tid_reject[:8]).exists()

    rc_missing = cli.main(["approve", str(uuid.uuid4())])
    assert rc_missing == 1
    assert "not paused" in capsys.readouterr().err.lower()


def test_cli_run_rejects_holdout_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "25")
    bench_dir = tmp_path / "benchmarks"
    holdout_task = _write_cli_task(bench_dir, "hold_task", split="holdout")
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://zenci:pw@127.0.0.1:5432/zenci",
        embedding_api_key="sk-emb-12345678",
        embedding_model="emb-m",
        benchmarks_dir=bench_dir,
    )
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(
        cli,
        "create_pool",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not open DB for holdout")),
    )
    rc = cli.main(["run", "--task", str(holdout_task)])
    assert rc == 1
    assert "holdout" in capsys.readouterr().err.lower()


def test_build_mcp_env_forwards_db_embedding_and_strips_llm_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.setenv("POSTGRES_PASSWORD", "never-leak-pg-pw")
    monkeypatch.setenv("TRIAGE_PRIMARY_API_KEY", "never-leak-triage")
    monkeypatch.setenv("PATCH_PRIMARY_API_KEY", "never-leak-patch")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-never-leak")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-never-leak")
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://zenci:pw@127.0.0.1:5432/zenci",
        embedding_base_url="https://emb.example.com/v1",
        embedding_api_key="sk-emb-ok",
        embedding_model="emb-m",
        triage_primary_api_key="never-leak-triage",
        patch_primary_api_key="never-leak-patch",
    )
    child_env = cli._build_mcp_env(settings)
    assert child_env["DATABASE_URL"] == "postgresql://zenci:pw@127.0.0.1:5432/zenci"
    assert child_env["EMBEDDING_API_KEY"] == "sk-emb-ok"
    assert child_env["EMBEDDING_MODEL"] == "emb-m"
    assert child_env["EMBEDDING_DIM"] == "1536"
    assert "POSTGRES_PASSWORD" not in child_env
    assert not any(k.startswith(("TRIAGE_", "PATCH_", "LANGFUSE_")) for k in child_env)


def test_cli_reexports_observability_redaction_and_validates_tiers_before_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from zenci.observability import collect_secrets, redact_text

    assert cli._collect_secrets is collect_secrets
    assert cli._redact is redact_text

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "25")
    bench_dir = tmp_path / "benchmarks"
    _write_cli_task(bench_dir, "cli_preflight")
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://zenci:pw@127.0.0.1:5432/zenci",
        embedding_api_key="sk-emb-12345678",
        embedding_model="emb-m",
        benchmarks_dir=bench_dir,
    )
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(
        cli,
        "create_pool",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not open DB pool")),
    )
    monkeypatch.setattr(
        cli.OpenAIEmbedder,
        "from_settings",
        lambda _s: (_ for _ in ()).throw(AssertionError("must not create embedder")),
    )
    rc = cli.main(["run", "--task", "cli_preflight"])
    assert rc == 1
    assert "TRIAGE_PRIMARY" in capsys.readouterr().err


def test_cli_wires_observability_flush_resume_and_redacted_trace_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import types

    import langgraph.checkpoint.postgres.aio as pg_ckpt

    import zenci.db as db_mod
    import zenci.graph.workflow as workflow_mod
    import zenci.mcp_server as mcp_mod

    monkeypatch.setenv("LANGGRAPH_STRICT_MSGPACK", "true")
    monkeypatch.setenv("LANGGRAPH_DEFAULT_RECURSION_LIMIT", "25")

    bench_dir = tmp_path / "benchmarks"
    _write_cli_task(bench_dir, "cli_obs_task")
    dry_run_dir = tmp_path / "dry-run"
    secret = "sk-lf-cli-secret-12345"
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://zenci:pw@127.0.0.1:5432/zenci",
        embedding_api_key="sk-emb-12345678",
        embedding_model="emb-m",
        triage_primary_base_url="https://llm.example.com/v1",
        triage_primary_api_key="sk-triage-1234",
        triage_primary_model="triage-m",
        patch_primary_base_url="https://llm.example.com/v1",
        patch_primary_api_key="sk-patch-5678",
        patch_primary_model="patch-m",
        langfuse_public_key="pk-lf-1234567890",
        langfuse_secret_key=secret,
        benchmarks_dir=bench_dir,
        dry_run_output_dir=dry_run_dir,
    )

    events: list[tuple[str, dict[str, Any]]] = []
    flushed = 0

    class _SpyObs:
        def update(self, **_kwargs: Any) -> None:
            return None

        def start_as_current_observation(self, **kwargs: Any) -> Any:
            from contextlib import contextmanager

            @contextmanager
            def _cm() -> Any:
                events.append(("child_start", kwargs))
                yield _SpyObs()

            return _cm()

    class _SpyClient:
        def start_as_current_observation(self, **kwargs: Any) -> Any:
            from contextlib import contextmanager

            @contextmanager
            def _cm() -> Any:
                events.append(("root_start", kwargs))
                yield _SpyObs()

            return _cm()

        def get_trace_url(self, *, trace_id: str | None = None) -> str | None:
            return f"https://langfuse.example/trace/{trace_id}?token={secret}"

        def flush(self) -> None:
            nonlocal flushed
            flushed += 1

    from contextlib import contextmanager

    @contextmanager
    def _noop_prop(**_kwargs: Any) -> Any:
        yield

    monkeypatch.setitem(
        sys.modules,
        "langfuse",
        types.SimpleNamespace(Langfuse=lambda **_k: _SpyClient(), propagate_attributes=_noop_prop),
    )

    checkpointer = _FakeCheckpointer()
    fake_pool = _FakePool()
    fake_emb = _FakeEmbedder([[0.0] * 1536])

    async def _noop_migrate(_pool: Any) -> None:
        return None

    async def _noop_index(*_a: Any, **_k: Any) -> int:
        return 0

    @asynccontextmanager
    async def _fake_mcp_session(*_a: Any, **_k: Any) -> Any:
        yield object()

    async def _fake_call_mcp(_session: Any, name: str, _args: dict[str, Any]) -> Any:
        if name == "retrieve_code_context":
            return []
        if name == "run_sandbox_tests":
            return SandboxRunResult(
                passed=True,
                exit_code=0,
                suite_type="public",
                stdout_tail="1 passed",
                stderr_tail="",
                boot_ms=25,
                execution_ms=10,
            ).model_dump(mode="json")
        raise AssertionError(f"unexpected tool {name}")

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_pool", lambda *_a, **_k: fake_pool)
    monkeypatch.setattr(db_mod, "migrate", _noop_migrate)
    monkeypatch.setattr(pg_ckpt, "AsyncPostgresSaver", lambda *_a, **_k: checkpointer)
    monkeypatch.setattr(cli.OpenAIEmbedder, "from_settings", lambda _s: fake_emb)
    monkeypatch.setattr(cli.ModelRouter, "from_settings", lambda _s: _FakeWorkflowRouter())
    monkeypatch.setattr(workflow_mod, "index_repository", _noop_index)
    monkeypatch.setattr(mcp_mod, "mcp_stdio_session", _fake_mcp_session)
    monkeypatch.setattr(workflow_mod, "call_mcp_tool", _fake_call_mcp)

    tid = str(uuid.uuid4())
    expected_trace_id = tid.replace("-", "")
    assert cli.main(["run", "--task", "cli_obs_task", "--thread-id", tid]) == 0
    out_run = capsys.readouterr().out
    assert (
        f"trace_url=https://langfuse.example/trace/{expected_trace_id}?token=[REDACTED]" in out_run
    )
    assert secret not in out_run
    assert flushed == 1
    run_root = next(p for n, p in events if n == "root_start")
    assert run_root["name"] == "zenci.remediation"

    events.clear()
    assert cli.main(["approve", tid, "--reviewer", "alice"]) == 0
    out_approve = capsys.readouterr().out
    assert (
        f"trace_url=https://langfuse.example/trace/{expected_trace_id}?token=[REDACTED]"
        in out_approve
    )
    assert secret not in out_approve
    assert flushed == 2
    resume_root = next(p for n, p in events if n == "root_start")
    assert resume_root["name"] == "zenci.remediation.resume"
    assert "input" not in resume_root

    # Error path (thread not paused) still calls flush().
    assert cli.main(["reject", str(uuid.uuid4()), "--reviewer", "bob"]) == 1
    capsys.readouterr()
    assert flushed == 3

    # Error path in run (pool.open fails) still calls flush().
    class _BoomPool(_FakePool):
        async def open(self, *, wait: bool = False, timeout: float = 30.0) -> None:
            del wait, timeout
            raise RuntimeError("db down")

    monkeypatch.setattr(cli, "create_pool", lambda *_a, **_k: _BoomPool())
    assert cli.main(["run", "--task", "cli_obs_task"]) == 1
    capsys.readouterr()
    assert flushed == 4
