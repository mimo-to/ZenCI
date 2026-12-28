from __future__ import annotations

import json
import subprocess
import sys
from contextlib import asynccontextmanager
from typing import Any

import httpx2
import openai
import pytest

import zenci.cli as cli
from zenci.config import Settings
from zenci.db import DbHealth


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
    )
    fake_pool = _FakePool()
    fake_emb = _FakeEmbedder([[0.01] * 1536])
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

    rc = cli.main(["smoke-test", "--target", "all", "--json"])
    assert rc == 0
    assert calls == ["verify_db_ready"]
    assert fake_pool.opened and fake_pool.closed
    assert fake_emb.closed

    raw_out = capsys.readouterr().out
    assert "super-db-pass" not in raw_out
    assert "sk-secret-key-1234567890" not in raw_out
    assert "hdr-secret-value" not in raw_out
    payload = json.loads(raw_out)
    assert payload["ok"] is True
    assert payload["checks"]["db"]["pgvector_version"] == "1.0.0"
    assert payload["checks"]["embeddings"]["dim"] == 1536
    assert payload["checks"]["embeddings"]["latency_ms"] >= 0.0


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
