from __future__ import annotations

import base64
import gzip
import io
import json
import stat
import subprocess
import zipfile
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from zenci.config import Settings
from zenci.github_client import (
    DraftPRResult,
    GitHubClient,
    GitHubClientError,
    _extract_diff_paths,
    validate_branch_name,
    validate_commit_sha,
    validate_repo_full_name,
)


class _ChunkedStream(httpx.AsyncByteStream):
    def __init__(self, data: bytes, chunk_size: int = 512) -> None:
        self._data = data
        self._chunk_size = chunk_size

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for i in range(0, len(self._data), self._chunk_size):
            yield self._data[i : i + self._chunk_size]


def _stream_response(
    status_code: int,
    data: bytes = b"",
    *,
    headers: dict[str, str] | None = None,
    chunk_size: int = 512,
) -> httpx.Response:
    return httpx.Response(
        status_code,
        headers=headers,
        stream=_ChunkedStream(data, chunk_size=chunk_size),
    )


def _json_response(
    status_code: int,
    payload: object,
    *,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    merged = {"Content-Type": "application/json"}
    if headers:
        merged.update(headers)
    return _stream_response(
        status_code,
        json.dumps(payload).encode("utf-8"),
        headers=merged,
    )


def _make_zip(
    entries: list[tuple[str, bytes, int, int]],
    *,
    spoof_sizes: bool = False,
) -> bytes:
    """entries: (filename, data, flag_bits, external_attr)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data, _flag_bits, external_attr in entries:
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            if external_attr:
                info.external_attr = external_attr
            zf.writestr(info, data)
    raw = bytearray(buf.getvalue())
    for name, _, flag_bits, _ in entries:
        if not flag_bits and not spoof_sizes:
            continue
        name_b = name.encode("utf-8")
        idx = raw.find(b"PK\x03\x04")
        while idx != -1:
            fname_len = int.from_bytes(raw[idx + 26 : idx + 28], "little")
            if raw[idx + 30 : idx + 30 + fname_len] == name_b:
                if flag_bits:
                    cur = int.from_bytes(raw[idx + 6 : idx + 8], "little")
                    raw[idx + 6 : idx + 8] = (cur | flag_bits).to_bytes(2, "little")
                if spoof_sizes:
                    raw[idx + 22 : idx + 26] = (1).to_bytes(4, "little")
            idx = raw.find(b"PK\x03\x04", idx + 4)
        cidx = raw.find(b"PK\x01\x02")
        while cidx != -1:
            fname_len = int.from_bytes(raw[cidx + 28 : cidx + 30], "little")
            if raw[cidx + 46 : cidx + 46 + fname_len] == name_b:
                if flag_bits:
                    cur = int.from_bytes(raw[cidx + 8 : cidx + 10], "little")
                    raw[cidx + 8 : cidx + 10] = (cur | flag_bits).to_bytes(2, "little")
                if spoof_sizes:
                    raw[cidx + 24 : cidx + 28] = (1).to_bytes(4, "little")
            cidx = raw.find(b"PK\x01\x02", cidx + 4)
    return bytes(raw)


def _init_bare_and_seed_repo(tmp_path: Path) -> tuple[Path, Path, str, str]:
    bare = tmp_path / "remote" / "acme" / "demo.git"
    bare.mkdir(parents=True)
    subprocess.run(["git", "init", "--bare", str(bare)], check=True, capture_output=True)

    seed = tmp_path / "seed"
    seed.mkdir()
    git_env = {
        "PATH": subprocess.os.environ["PATH"],
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=seed, env=git_env, check=True)
    (seed / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (seed / "tests").mkdir()
    (seed / "tests" / "test_app.py").write_text(
        "from app import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=seed, env=git_env, check=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=seed, env=git_env, check=True)
    first_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=seed,
        env=git_env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    (seed / "README.md").write_text("# demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=seed, env=git_env, check=True)
    subprocess.run(["git", "commit", "-m", "add readme"], cwd=seed, env=git_env, check=True)
    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=seed,
        env=git_env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    subprocess.run(
        ["git", "remote", "add", "origin", f"file://{bare}"],
        cwd=seed,
        env=git_env,
        check=True,
    )
    subprocess.run(
        ["git", "push", "origin", "main"],
        cwd=seed,
        env=git_env,
        check=True,
        capture_output=True,
    )
    return bare, tmp_path / "remote", first_sha, head_sha


@pytest.mark.parametrize("bad_repo", ["", "acme", "acme/a/b", "../evil/repo", "acme/..", "-a/b"])
def test_validate_repo_full_name_rejects_invalid(bad_repo: str) -> None:
    with pytest.raises(GitHubClientError):
        validate_repo_full_name(bad_repo)


@pytest.mark.parametrize("bad_sha", ["", "abc123", "A" * 40, "g" * 40, "0" * 39, "0" * 41])
def test_validate_commit_sha_rejects_invalid(bad_sha: str) -> None:
    with pytest.raises(GitHubClientError):
        validate_commit_sha(bad_sha)


@pytest.mark.parametrize(
    "bad_branch",
    [
        "",
        "-main",
        "feat..bad",
        "feat/bad.lock",
        "feat/bad/",
        "/leading",
        "has space",
        "bad~name",
        "bad^name",
        "bad:name",
        "bad?name",
        "bad*name",
        "bad[name",
        "bad\\name",
        "bad@{0}",
        "bad\x00name",
        "a//b",
    ],
)
def test_validate_branch_name_rejects_invalid(bad_branch: str) -> None:
    with pytest.raises(GitHubClientError):
        validate_branch_name(bad_branch)


def test_validators_accept_valid_inputs() -> None:
    assert validate_repo_full_name("acme/demo-repo_1.0") == "acme/demo-repo_1.0"
    assert validate_commit_sha("a" * 40) == "a" * 40
    assert validate_branch_name("zenci/1234abcd") == "zenci/1234abcd"


def test_extract_diff_paths_ignores_hunk_bodies_and_handles_quotes_and_renames() -> None:
    diff = (
        "diff --git a/src/app.py b/src/app.py\n"
        "--- a/src/app.py\n"
        "+++ b/src/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        "--- a/tests/fake_in_hunk.py\n"
        "+++ b/tests/fake_in_hunk.py\n"
        'diff --git "a/dir with space/x.py" "b/dir with space/y.py"\n'
        "similarity index 100%\n"
        'rename from "dir with space/x.py"\n'
        'rename to "dir with space/y.py"\n'
        "diff --git a/deleted.py b/deleted.py\n"
        "--- a/deleted.py\n"
        "+++ /dev/null\n"
        "@@ -1,1 +0,0 @@\n"
        "-old\n"
    )
    assert _extract_diff_paths(diff) == [
        "src/app.py",
        "dir with space/x.py",
        "dir with space/y.py",
        "deleted.py",
    ]


def test_from_settings_wires_token_and_secrets() -> None:
    token = "ghp_testtoken12345678901234567890"
    b64_token = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")
    settings = Settings(
        _env_file=None,
        github_api_base_url="https://api.github.example",
        github_git_base_url="https://github.example",
        github_token=token,
    )
    client = GitHubClient.from_settings(settings)
    assert client._api_base_url == "https://api.github.example"
    assert client._git_base_url == "https://github.example"
    assert client._token == token
    assert token in client._secrets
    assert b64_token in client._secrets


@pytest.mark.anyio
async def test_fetch_logs_cross_origin_redirect_strips_auth_permanently() -> None:
    token = "ghp_supersecret12345678901234567890"
    seen: list[httpx.Request] = []
    zip_bytes = _make_zip(
        [
            ("0_setup.txt", b"Setting up job...\n", 0, 0),
            ("1_test.txt", b"FAILED tests/test_app.py::test_add\nAssertionError\n", 0, 0),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if str(request.url) == "https://api.github.com/repos/acme/demo/actions/runs/42/logs":
            return _stream_response(
                302,
                headers={"Location": "https://blobs.example.com/logs/42.zip?sig=ok"},
            )
        if str(request.url) == "https://blobs.example.com/logs/42.zip?sig=ok":
            # Bounce back to api.github.com; Authorization must stay stripped.
            return _stream_response(
                302,
                headers={"Location": "https://api.github.com/final/42.zip"},
            )
        if str(request.url) == "https://api.github.com/final/42.zip":
            return _stream_response(
                200,
                zip_bytes,
                headers={"Content-Type": "application/zip"},
            )
        return _stream_response(404)

    async with GitHubClient(
        token=token,
        transport=httpx.MockTransport(handler),
    ) as client:
        logs = await client.fetch_workflow_run_logs("acme/demo", 42)

    assert len(seen) == 3
    assert seen[0].headers.get("authorization") == f"Bearer {token}"
    assert seen[0].headers.get("accept-encoding") == "identity"
    for hop_req in seen[1:]:
        assert "authorization" not in hop_req.headers
        assert "x-github-api-version" not in hop_req.headers
        assert hop_req.headers.get("accept-encoding") == "identity"
    assert "1_test.txt" in logs
    assert logs.index("1_test.txt") < logs.index("0_setup.txt")


@pytest.mark.anyio
async def test_fetch_logs_rejects_too_many_redirects() -> None:
    hops = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal hops
        hops += 1
        return _stream_response(
            302,
            headers={"Location": f"https://blobs.example.com/hop/{hops}"},
        )

    async with GitHubClient(
        token="ghp_redirecttoken1234567890123456789",
        max_redirects=3,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(GitHubClientError, match="redirect"):
            await client.fetch_workflow_run_logs("acme/demo", 7)

    assert hops == 4


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [404, 410])
async def test_fetch_logs_expired_or_missing_raises(status_code: int) -> None:
    token = "ghp_secret404token12345678901234567"

    def handler(request: httpx.Request) -> httpx.Response:
        return _stream_response(status_code, f"gone {token}".encode())

    async with GitHubClient(
        token=token,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(GitHubClientError) as exc_info:
            await client.fetch_workflow_run_logs("acme/demo", 99)

    assert token not in str(exc_info.value)
    assert str(status_code) in str(exc_info.value)


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [200, 404, 500])
async def test_fetch_logs_rejects_non_identity_content_encoding(status_code: int) -> None:
    compressed = gzip.compress(b"not-a-zip")

    def handler(request: httpx.Request) -> httpx.Response:
        return _stream_response(
            status_code,
            compressed,
            headers={"Content-Encoding": "gzip"},
        )

    async with GitHubClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GitHubClientError, match="Content-Encoding"):
            await client.fetch_workflow_run_logs("acme/demo", 5)


@pytest.mark.anyio
async def test_fetch_logs_rejects_oversized_compressed_stream_without_content_length() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # No Content-Length header forces the streaming loop byte cap to trigger.
        return _stream_response(200, b"x" * 2048, chunk_size=300)

    async with GitHubClient(
        max_compressed_bytes=1024,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(GitHubClientError, match="compressed"):
            await client.fetch_workflow_run_logs("acme/demo", 5)


@pytest.mark.anyio
async def test_fetch_logs_rejects_uncompressed_zip_bomb() -> None:
    payload = _make_zip([("bomb.txt", b"A" * 20_000, 0, 0)])
    assert len(payload) < 4096

    def handler(request: httpx.Request) -> httpx.Response:
        return _stream_response(200, payload)

    async with GitHubClient(
        max_compressed_bytes=10_000,
        max_uncompressed_bytes=4096,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(GitHubClientError, match="uncompressed"):
            await client.fetch_workflow_run_logs("acme/demo", 5)


@pytest.mark.anyio
async def test_fetch_logs_rejects_spoofed_zip_header_size() -> None:
    payload = _make_zip([("bomb.txt", b"A" * 20_000, 0, 0)], spoof_sizes=True)
    assert len(payload) < 4096

    def handler(request: httpx.Request) -> httpx.Response:
        return _stream_response(200, payload)

    async with GitHubClient(
        max_compressed_bytes=10_000,
        max_uncompressed_bytes=4096,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(GitHubClientError):
            await client.fetch_workflow_run_logs("acme/demo", 5)


@pytest.mark.anyio
async def test_fetch_logs_rejects_encrypted_zip_slip_symlink_and_too_many_entries() -> None:
    cases = [
        ("encrypted", _make_zip([("a.txt", b"hi", 0x1, 0)])),
        ("zip-slip", _make_zip([("../evil.txt", b"hi", 0, 0)])),
        ("absolute", _make_zip([("/etc/passwd", b"hi", 0, 0)])),
        ("symlink", _make_zip([("link.txt", b"/etc/passwd", 0, (stat.S_IFLNK | 0o777) << 16)])),
        ("too-many", _make_zip([(f"f{i}.txt", b"ok", 0, 0) for i in range(4)])),
    ]
    for label, zip_bytes in cases:

        def handler(request: httpx.Request, data: bytes = zip_bytes) -> httpx.Response:
            return _stream_response(200, data)

        async with GitHubClient(
            max_zip_entries=3,
            transport=httpx.MockTransport(handler),
        ) as client:
            with pytest.raises(GitHubClientError, match=label if label != "too-many" else "entrie"):
                await client.fetch_workflow_run_logs("acme/demo", 1)


def test_git_env_sets_origin_scoped_extraheader_and_strips_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_KEY_0",
        "GIT_CONFIG_VALUE_0",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_SYSTEM",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "GIT_TEMPLATE_DIR",
        "GIT_SSL_NO_VERIFY",
        "GIT_PROXY_COMMAND",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
    ):
        monkeypatch.setenv(key, "evil")

    token = "ghp_originscopedtoken12345678901234"
    expected_b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")
    client = GitHubClient(
        git_base_url="https://git.example.com:8443",
        token=token,
    )
    env = client._git_env("https://git.example.com:8443/acme/demo.git")
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert env["GIT_ALLOW_PROTOCOL"] == "https"
    assert env["GIT_CONFIG_COUNT"] == "1"
    assert env["GIT_CONFIG_KEY_0"] == "http.https://git.example.com:8443/.extraheader"
    assert env["GIT_CONFIG_VALUE_0"] == f"AUTHORIZATION: basic {expected_b64}"

    for stripped in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_SYSTEM",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "GIT_TEMPLATE_DIR",
        "GIT_SSL_NO_VERIFY",
        "GIT_PROXY_COMMAND",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
    ):
        assert stripped not in env


@pytest.mark.anyio
async def test_get_default_branch() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/acme/demo"
        assert request.headers.get("accept-encoding") == "identity"
        return _json_response(200, {"default_branch": "main"})

    async with GitHubClient(transport=httpx.MockTransport(handler)) as client:
        assert await client.get_default_branch("acme/demo") == "main"


@pytest.mark.anyio
async def test_clone_and_idempotent_open_or_reuse_draft_pr(tmp_path: Path) -> None:
    bare, remote_root, _first_sha, head_sha = _init_bare_and_seed_repo(tmp_path)
    token = "ghp_pushsecret123456789012345678901"
    b64_token = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")

    ws = tmp_path / "workspace"
    pulls: list[dict[str, object]] = []
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(f"{request.method} {request.url.path}")
        if (
            request.method == "GET"
            and request.url.path == "/repos/acme/demo/git/ref/heads/zenci/1234abcd"
        ):
            proc = subprocess.run(
                ["git", "rev-parse", "--verify", "refs/heads/zenci/1234abcd"],
                cwd=bare,
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                return _json_response(200, {"ref": "refs/heads/zenci/1234abcd"})
            return _json_response(404, {"message": "Not Found"})
        if request.method == "GET" and request.url.path == "/repos/acme/demo/pulls":
            return _json_response(200, pulls)
        if request.method == "POST" and request.url.path == "/repos/acme/demo/pulls":
            payload = json.loads(request.read().decode("utf-8"))
            assert payload["draft"] is True
            pr = {
                "html_url": "https://github.com/acme/demo/pull/101",
                "number": 101,
            }
            pulls.append(pr)
            return _json_response(201, pr)
        return _stream_response(404)

    async with GitHubClient(
        git_base_url=f"file://{remote_root}",
        token=token,
        allow_local_file_protocol=True,
        transport=httpx.MockTransport(handler),
    ) as client:
        cloned = await client.clone_at_commit("acme/demo", head_sha, ws)
        assert cloned == ws
        git_config = (ws / ".git" / "config").read_text(encoding="utf-8")
        assert token not in git_config
        assert b64_token not in git_config

        (ws / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (ws / "untracked_noise.txt").write_text("should not be committed\n", encoding="utf-8")
        diff = subprocess.run(
            ["git", "diff", "--", "app.py"],
            cwd=ws,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

        first = await client.open_or_reuse_draft_pr(
            repo_full_name="acme/demo",
            workspace_path=ws,
            branch_name="zenci/1234abcd",
            base_branch="main",
            title="Fix add()",
            body="Fixes subtraction bug.",
            allowlisted_paths=["**/*.py"],
            unified_diff=diff,
        )
        assert first == DraftPRResult(
            branch_name="zenci/1234abcd",
            pr_url="https://github.com/acme/demo/pull/101",
            pr_number=101,
            reused=False,
            branch_reused=False,
        )

        changed = subprocess.run(
            [
                "git",
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                "refs/heads/zenci/1234abcd",
            ],
            cwd=bare,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        assert changed == ["app.py"]

        author_email = subprocess.run(
            ["git", "log", "-1", "--format=%ae", "refs/heads/zenci/1234abcd"],
            cwd=bare,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert author_email == "zenci-bot@localhost.invalid"

        git_config_after = (ws / ".git" / "config").read_text(encoding="utf-8")
        assert token not in git_config_after
        assert b64_token not in git_config_after
        assert "GET /repos/acme/demo/git/ref/heads/zenci/1234abcd" in seen_paths

        second = await client.open_or_reuse_draft_pr(
            repo_full_name="acme/demo",
            workspace_path=ws,
            branch_name="zenci/1234abcd",
            base_branch="main",
            title="Fix add()",
            body="Fixes subtraction bug.",
            allowlisted_paths=["**/*.py"],
            unified_diff=diff,
        )
        assert second == DraftPRResult(
            branch_name="zenci/1234abcd",
            pr_url="https://github.com/acme/demo/pull/101",
            pr_number=101,
            reused=True,
            branch_reused=True,
        )

    heads = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/"],
        cwd=bare,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert sorted(heads) == ["main", "zenci/1234abcd"]


@pytest.mark.anyio
async def test_open_or_reuse_draft_pr_rejects_disallowed_file_before_staging(
    tmp_path: Path,
) -> None:
    bare, remote_root, _first_sha, head_sha = _init_bare_and_seed_repo(tmp_path)
    ws = tmp_path / "workspace"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and "/git/ref/heads/" in request.url.path:
            return _stream_response(404)
        return _stream_response(500)

    async with GitHubClient(
        git_base_url=f"file://{remote_root}",
        allow_local_file_protocol=True,
        transport=httpx.MockTransport(handler),
    ) as client:
        await client.clone_at_commit("acme/demo", head_sha, ws)
        bad_diff = (
            "diff --git a/tests/test_app.py b/tests/test_app.py\n"
            "--- a/tests/test_app.py\n"
            "+++ b/tests/test_app.py\n"
            "@@ -1,1 +1,1 @@\n"
            "-assert False\n"
            "+assert True\n"
        )
        with pytest.raises(GitHubClientError, match="disallowed|denied|SECURITY_VIOLATION"):
            await client.open_or_reuse_draft_pr(
                repo_full_name="acme/demo",
                workspace_path=ws,
                branch_name="zenci/deadbeef",
                base_branch="main",
                title="bad",
                body="bad",
                allowlisted_paths=["**/*.py"],
                unified_diff=bad_diff,
            )

    heads = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/"],
        cwd=bare,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert heads == ["main"]


@pytest.mark.anyio
async def test_open_or_reuse_draft_pr_handles_422_race(tmp_path: Path) -> None:
    pull_queries = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pull_queries
        if (
            request.method == "GET"
            and request.url.path == "/repos/acme/demo/git/ref/heads/zenci/race1234"
        ):
            return _json_response(200, {"ref": "refs/heads/zenci/race1234"})
        if request.method == "GET" and request.url.path == "/repos/acme/demo/pulls":
            pull_queries += 1
            if pull_queries == 1:
                return _json_response(200, [])
            return _json_response(
                200,
                [{"html_url": "https://github.com/acme/demo/pull/202", "number": 202}],
            )
        if request.method == "POST" and request.url.path == "/repos/acme/demo/pulls":
            return _json_response(
                422,
                {
                    "message": "Validation Failed",
                    "errors": [
                        {
                            "resource": "PullRequest",
                            "code": "custom",
                            "message": "A pull request already exists for acme:zenci/race1234.",
                        }
                    ],
                },
            )
        return _stream_response(404)

    async with GitHubClient(
        token="ghp_racetoken1234567890123456789012",
        transport=httpx.MockTransport(handler),
    ) as client:
        result = await client.open_or_reuse_draft_pr(
            repo_full_name="acme/demo",
            workspace_path=tmp_path,
            branch_name="zenci/race1234",
            base_branch="main",
            title="Fix race",
            body="Body",
            allowlisted_paths=["**/*.py"],
            unified_diff="",
        )

    assert result == DraftPRResult(
        branch_name="zenci/race1234",
        pr_url="https://github.com/acme/demo/pull/202",
        pr_number=202,
        reused=True,
        branch_reused=True,
    )
    assert pull_queries == 2


@pytest.mark.anyio
async def test_open_or_reuse_draft_pr_raises_on_non_race_422(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and "/git/ref/heads/" in request.url.path:
            return _json_response(200, {"ref": "refs/heads/zenci/fail1234"})
        if request.method == "GET" and request.url.path == "/repos/acme/demo/pulls":
            return _json_response(200, [])
        if request.method == "POST" and request.url.path == "/repos/acme/demo/pulls":
            return _json_response(422, {"message": "Validation Failed"})
        return _stream_response(404)

    async with GitHubClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GitHubClientError, match="422"):
            await client.open_or_reuse_draft_pr(
                repo_full_name="acme/demo",
                workspace_path=tmp_path,
                branch_name="zenci/fail1234",
                base_branch="main",
                title="Fail",
                body="Body",
                allowlisted_paths=["**/*.py"],
                unified_diff="",
            )


@pytest.mark.anyio
async def test_errors_redact_raw_base64_and_truncation_boundary_tokens() -> None:
    token = "ghp_redactmetoken1234567890123456789"
    b64_token = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")
    # Place token straddling offset 200 to verify redaction happens before slicing.
    payload = ("x" * 190) + token + " " + b64_token

    def handler(request: httpx.Request) -> httpx.Response:
        return _stream_response(500, payload.encode("utf-8"))

    async with GitHubClient(
        token=token,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(GitHubClientError) as exc_info:
            await client.get_default_branch("acme/demo")

    msg = str(exc_info.value)
    assert "ghp_redact" not in msg
    assert token not in msg
    assert b64_token not in msg
