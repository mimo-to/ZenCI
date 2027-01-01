from __future__ import annotations

import asyncio
import base64
import io
import os
import re
import stat
import subprocess
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

import httpx

from zenci.config import Settings
from zenci.observability import redact_text
from zenci.patcher import PatchError, validate_repo_path

_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_BAD_BRANCH_CHARS_RE = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]")
_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_GIT_OVERRIDE_ENV_KEYS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_SYSTEM",
    "GIT_ASKPASS",
    "SSH_ASKPASS",
    "GIT_TEMPLATE_DIR",
    "GIT_SSL_NO_VERIFY",
    "GIT_PROXY_COMMAND",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
)
_PRIORITY_MARKERS = ("FAILED", "ERROR", "Traceback", "AssertionError")
_ZIP_READ_CHUNK_BYTES = 65_536
_MAX_ERROR_BODY_BYTES = 4_096
_MAX_API_RESPONSE_BYTES = 2 * 1024 * 1024
_BOT_NAME = "ZenCI Bot"
_BOT_EMAIL = "zenci-bot@users.noreply.github.com"
_USER_AGENT = "ZenCI"


class GitHubClientError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str = "GITHUB_ERROR",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


@dataclass(frozen=True, slots=True)
class DraftPRResult:
    branch_name: str
    pr_url: str
    pr_number: int
    reused: bool
    branch_reused: bool


def validate_repo_full_name(repo_full_name: str) -> str:
    if not isinstance(repo_full_name, str) or not repo_full_name:
        raise GitHubClientError("repo_full_name must be a non-empty owner/repo string")
    parts = repo_full_name.split("/")
    if len(parts) != 2:
        raise GitHubClientError(f"repo_full_name must be owner/repo: {repo_full_name!r}")
    owner, repo = parts
    if owner in (".", "..") or repo in (".", ".."):
        raise GitHubClientError(f"repo_full_name contains invalid segment: {repo_full_name!r}")
    if not _REPO_SEGMENT_RE.match(owner) or not _REPO_SEGMENT_RE.match(repo):
        raise GitHubClientError(f"repo_full_name contains invalid characters: {repo_full_name!r}")
    return repo_full_name


def validate_commit_sha(commit_sha: str) -> str:
    if not isinstance(commit_sha, str) or not _COMMIT_SHA_RE.match(commit_sha):
        raise GitHubClientError(f"commit_sha must be 40 lowercase hex chars: {commit_sha!r}")
    return commit_sha


def validate_branch_name(branch_name: str) -> str:
    if not isinstance(branch_name, str) or not branch_name:
        raise GitHubClientError("branch_name must be non-empty")
    if branch_name.startswith("-") or branch_name.startswith("/") or branch_name.endswith("/"):
        raise GitHubClientError(f"invalid branch_name: {branch_name!r}")
    if branch_name.endswith(".lock") or ".." in branch_name or "@{" in branch_name:
        raise GitHubClientError(f"invalid branch_name: {branch_name!r}")
    if "//" in branch_name or _BAD_BRANCH_CHARS_RE.search(branch_name):
        raise GitHubClientError(f"invalid branch_name: {branch_name!r}")
    for seg in branch_name.split("/"):
        if not seg or seg in (".", "..") or seg.startswith(".") or seg.endswith(".lock"):
            raise GitHubClientError(f"invalid branch_name segment: {branch_name!r}")
    return branch_name


def _validate_workflow_run_id(workflow_run_id: int) -> int:
    if isinstance(workflow_run_id, bool) or not isinstance(workflow_run_id, int):
        raise GitHubClientError("workflow_run_id must be a positive integer")
    if workflow_run_id <= 0:
        raise GitHubClientError("workflow_run_id must be a positive integer")
    return workflow_run_id


def _validate_zip_member_name(name: str) -> None:
    if not name or "\x00" in name or "\\" in name:
        raise GitHubClientError(f"zip-slip: invalid entry name {name!r}")
    if name.startswith("/"):
        raise GitHubClientError(f"zip-slip: absolute entry path {name!r}")
    if len(name) >= 2 and name[1] == ":" and name[0].isalpha():
        raise GitHubClientError(f"zip-slip: drive-qualified entry path {name!r}")
    for seg in name.split("/"):
        if seg == "..":
            raise GitHubClientError(f"zip-slip: parent traversal in entry {name!r}")


def _unquote_git_path(raw: str) -> str:
    if not (len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"'):
        return raw
    inner = raw[1:-1]
    out = bytearray()
    i = 0
    escapes = {
        "a": b"\a",
        "b": b"\b",
        "f": b"\f",
        "n": b"\n",
        "r": b"\r",
        "t": b"\t",
        "v": b"\v",
        "\\": b"\\",
        '"': b'"',
    }
    while i < len(inner):
        ch = inner[i]
        if ch == "\\" and i + 1 < len(inner):
            nxt = inner[i + 1]
            if nxt in escapes:
                out.extend(escapes[nxt])
                i += 2
                continue
            if i + 3 < len(inner) and all(c in "01234567" for c in inner[i + 1 : i + 4]):
                out.append(int(inner[i + 1 : i + 4], 8) & 0xFF)
                i += 4
                continue
            raise GitHubClientError(f"unsupported escape sequence in diff path: {raw!r}")
        out.extend(ch.encode("utf-8"))
        i += 1
    return out.decode("utf-8", errors="surrogateescape")


def _parse_diff_git_paths(rest: str) -> tuple[str, str] | None:
    tokens: list[str] = []
    i = 0
    n = len(rest)
    while i < n and len(tokens) < 2:
        while i < n and rest[i] == " ":
            i += 1
        if i >= n:
            break
        if rest[i] == '"':
            j = i + 1
            while j < n:
                if rest[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if rest[j] == '"':
                    j += 1
                    break
                j += 1
            tokens.append(_unquote_git_path(rest[i:j]))
            i = j
        else:
            j = rest.find(" ", i)
            if j == -1:
                j = n
            tokens.append(rest[i:j])
            i = j
    if len(tokens) == 2:
        return tokens[0], tokens[1]
    return None


def _extract_diff_paths(unified_diff: str) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    pending_git_paths: list[str] = []
    saw_file_header = False
    old_rem = 0
    new_rem = 0

    def _add(raw: str, prefix: str | None) -> None:
        cleaned = _unquote_git_path(raw.strip())
        if not cleaned or cleaned == "/dev/null":
            return
        if prefix is not None and cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
        if cleaned not in seen:
            seen.add(cleaned)
            paths.append(cleaned)

    def _flush_pending() -> None:
        nonlocal pending_git_paths, saw_file_header
        if pending_git_paths and not saw_file_header:
            _add(pending_git_paths[0], "a/")
            _add(pending_git_paths[1], "b/")
        pending_git_paths = []
        saw_file_header = False

    for line in unified_diff.splitlines():
        if old_rem > 0 or new_rem > 0:
            if line.startswith(" "):
                old_rem = max(0, old_rem - 1)
                new_rem = max(0, new_rem - 1)
            elif line.startswith("-"):
                old_rem = max(0, old_rem - 1)
            elif line.startswith("+"):
                new_rem = max(0, new_rem - 1)
            elif line.startswith("\\"):
                pass
            else:
                old_rem = 0
                new_rem = 0
            continue

        hunk = _HUNK_HEADER_RE.match(line)
        if hunk:
            old_rem = int(hunk.group(1)) if hunk.group(1) is not None else 1
            new_rem = int(hunk.group(2)) if hunk.group(2) is not None else 1
            continue

        if line.startswith("diff --git "):
            _flush_pending()
            parsed = _parse_diff_git_paths(line[11:])
            if parsed is not None:
                pending_git_paths = [parsed[0], parsed[1]]
            continue

        if line.startswith("--- "):
            saw_file_header = True
            _add(line[4:].split("\t", 1)[0], "a/")
        elif line.startswith("+++ "):
            saw_file_header = True
            _add(line[4:].split("\t", 1)[0], "b/")
        elif line.startswith("rename from "):
            saw_file_header = True
            _add(line[12:], None)
        elif line.startswith("rename to "):
            saw_file_header = True
            _add(line[10:], None)

    _flush_pending()
    return paths


def _check_base_url(
    raw_url: str,
    *,
    allow_insecure_http: bool,
    allow_local_file_protocol: bool,
    label: str,
) -> str:
    cleaned = raw_url.rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.query or parsed.fragment:
        raise GitHubClientError(f"{label} must not contain query or fragment")
    if parsed.scheme == "https":
        if not parsed.netloc:
            raise GitHubClientError(f"{label} must include a host")
        if parsed.username is not None or parsed.password is not None:
            raise GitHubClientError(f"{label} must not embed credentials")
        return cleaned
    if parsed.scheme == "http" and allow_insecure_http:
        if not parsed.netloc:
            raise GitHubClientError(f"{label} must include a host")
        if parsed.username is not None or parsed.password is not None:
            raise GitHubClientError(f"{label} must not embed credentials")
        return cleaned
    if parsed.scheme == "file" and allow_local_file_protocol:
        return cleaned
    raise GitHubClientError(f"{label} must use https:// scheme")


class GitHubClient:
    def __init__(
        self,
        *,
        api_base_url: str = "https://api.github.com",
        git_base_url: str = "https://github.com",
        token: str | None = None,
        http_timeout_s: float = 30.0,
        git_timeout_s: float = 60.0,
        max_redirects: int = 3,
        max_compressed_bytes: int = 25 * 1024 * 1024,
        max_uncompressed_bytes: int = 10 * 1024 * 1024,
        max_zip_entries: int = 100,
        allow_insecure_http: bool = False,
        allow_local_file_protocol: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
        secrets: Sequence[str] = (),
    ) -> None:
        self._api_base_url = _check_base_url(
            api_base_url,
            allow_insecure_http=allow_insecure_http,
            allow_local_file_protocol=False,
            label="GITHUB_API_BASE_URL",
        )
        self._git_base_url = _check_base_url(
            git_base_url,
            allow_insecure_http=allow_insecure_http,
            allow_local_file_protocol=allow_local_file_protocol,
            label="GITHUB_GIT_BASE_URL",
        )
        self._api_parsed = urlsplit(self._api_base_url)
        self._token = token if token else None
        self._b64_token = (
            base64.b64encode(f"x-access-token:{self._token}".encode()).decode("ascii")
            if self._token
            else None
        )
        self._http_timeout_s = http_timeout_s
        self._git_timeout_s = git_timeout_s
        self._max_redirects = max_redirects
        self._max_compressed_bytes = max_compressed_bytes
        self._max_uncompressed_bytes = max_uncompressed_bytes
        self._max_zip_entries = max_zip_entries
        self._allow_insecure_http = allow_insecure_http
        self._allow_local_file_protocol = allow_local_file_protocol

        secret_set = {s for s in secrets if s}
        if self._token:
            secret_set.add(self._token)
        if self._b64_token:
            secret_set.add(self._b64_token)
        self._secrets: tuple[str, ...] = tuple(sorted(secret_set, key=len, reverse=True))

        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(http_timeout_s),
            follow_redirects=False,
            transport=transport,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        allow_insecure_http: bool = False,
        allow_local_file_protocol: bool = False,
    ) -> GitHubClient:
        from zenci.observability import collect_secrets

        return cls(
            api_base_url=settings.github_api_base_url,
            git_base_url=settings.github_git_base_url,
            token=settings.github_token,
            allow_insecure_http=allow_insecure_http,
            allow_local_file_protocol=allow_local_file_protocol,
            transport=transport,
            secrets=collect_secrets(settings),
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> GitHubClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def _redact(self, text: str) -> str:
        return redact_text(text, self._secrets)

    def _api_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Accept-Encoding": "identity",
            "User-Agent": _USER_AGENT,
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _redirect_headers(self, url: str, *, crossed_origin: bool) -> tuple[dict[str, str], bool]:
        if crossed_origin:
            return {"Accept-Encoding": "identity", "User-Agent": _USER_AGENT}, True
        parsed = urlsplit(url)
        same_origin = (parsed.scheme, parsed.netloc) == (
            self._api_parsed.scheme,
            self._api_parsed.netloc,
        )
        if same_origin:
            return self._api_headers(), False
        return {"Accept-Encoding": "identity", "User-Agent": _USER_AGENT}, True

    async def _read_bounded_raw(
        self,
        resp: httpx.Response,
        *,
        max_bytes: int,
        label: str,
        truncate_ok: bool = False,
    ) -> bytearray:
        content_encoding = resp.headers.get("content-encoding", "").strip().lower()
        if content_encoding and content_encoding != "identity":
            raise GitHubClientError(
                f"unexpected Content-Encoding for {label}: {content_encoding!r}"
            )

        if not truncate_ok:
            content_length = resp.headers.get("content-length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError:
                    declared = -1
                if declared > max_bytes:
                    raise GitHubClientError(f"{label} exceeds size cap ({max_bytes} bytes)")

        buf = bytearray()
        async for chunk in resp.aiter_raw(chunk_size=_ZIP_READ_CHUNK_BYTES):
            if len(buf) + len(chunk) > max_bytes:
                if truncate_ok:
                    buf.extend(chunk[: max_bytes - len(buf)])
                    break
                raise GitHubClientError(f"{label} exceeds size cap ({max_bytes} bytes)")
            buf.extend(chunk)
        return buf

    async def _api_request(
        self,
        method: str,
        url: str,
        *,
        json_body: dict[str, object] | None = None,
    ) -> tuple[int, str]:
        self._http.cookies.clear()
        try:
            async with self._http.stream(
                method,
                url,
                headers=self._api_headers(),
                json=json_body,
            ) as resp:
                raw = await self._read_bounded_raw(
                    resp,
                    max_bytes=_MAX_API_RESPONSE_BYTES,
                    label="GitHub API response",
                )
                return resp.status_code, raw.decode("utf-8", errors="replace")
        except httpx.HTTPError as exc:
            raise GitHubClientError(self._redact(f"HTTP error calling GitHub API: {exc}")) from exc

    def _parse_json_body(self, text: str, *, context: str) -> object:
        import json

        try:
            return json.loads(text)
        except ValueError as exc:
            raise GitHubClientError(
                self._redact(f"invalid JSON in {context}: {exc}"),
            ) from exc

    def _validate_redirect_url(self, current_url: str, location: str) -> str:
        next_url = urljoin(current_url, location)
        parsed = urlsplit(next_url)
        if parsed.username is not None or parsed.password is not None:
            raise GitHubClientError("redirect URL must not contain userinfo")
        if parsed.scheme == "https" and parsed.netloc:
            return next_url
        if (
            parsed.scheme == "http"
            and parsed.netloc
            and self._allow_insecure_http
            and (parsed.scheme, parsed.netloc) == (self._api_parsed.scheme, self._api_parsed.netloc)
        ):
            return next_url
        raise GitHubClientError(f"rejected redirect URL scheme: {parsed.scheme!r}")

    def _git_env(self, remote_url: str) -> dict[str, str]:
        env: dict[str, str] = {}
        for key, value in os.environ.items():
            if key in _GIT_OVERRIDE_ENV_KEYS:
                continue
            if key.startswith("GIT_CONFIG_KEY_") or key.startswith("GIT_CONFIG_VALUE_"):
                continue
            env[key] = value

        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_CONFIG_GLOBAL"] = "/dev/null"

        protocols = ["https"]
        if self._allow_insecure_http:
            protocols.append("http")
        if self._allow_local_file_protocol:
            protocols.append("file")
        env["GIT_ALLOW_PROTOCOL"] = ":".join(protocols)

        parsed = urlsplit(remote_url)
        if self._b64_token and (
            parsed.scheme == "https" or (parsed.scheme == "http" and self._allow_insecure_http)
        ):
            origin = f"{parsed.scheme}://{parsed.netloc}/"
            env["GIT_CONFIG_COUNT"] = "1"
            env["GIT_CONFIG_KEY_0"] = f"http.{origin}.extraheader"
            env["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: basic {self._b64_token}"

        return env

    def _remote_url(self, repo_full_name: str) -> str:
        return f"{self._git_base_url}/{repo_full_name}.git"

    def _run_git(
        self,
        args: Sequence[str],
        *,
        cwd: Path,
        env: dict[str, str],
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = ["git", *args]
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._git_timeout_s,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise GitHubClientError(
                self._redact(f"git command failed ({args[0]}): {exc}"),
                code="GIT_ERROR",
            ) from exc
        if check and proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise GitHubClientError(
                self._redact(f"git {args[0]} exited {proc.returncode}: {detail}"),
                code="GIT_ERROR",
            )
        return proc

    def _extract_zip_logs(self, raw_bytes: bytes | bytearray) -> str:
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
        except (zipfile.BadZipFile, OSError) as exc:
            raise GitHubClientError(f"invalid workflow log zip archive: {exc}") from exc

        with zf:
            infos = zf.infolist()
            if len(infos) > self._max_zip_entries:
                raise GitHubClientError(
                    "workflow log zip has too many entries "
                    f"({len(infos)} > {self._max_zip_entries})"
                )

            total_uncompressed = 0
            priority_parts: list[str] = []
            other_parts: list[str] = []

            for info in infos:
                if info.flag_bits & 0x41:
                    raise GitHubClientError(f"encrypted zip entry rejected: {info.filename!r}")
                _validate_zip_member_name(info.filename)
                mode = (info.external_attr >> 16) & 0o170000
                if stat.S_ISLNK(mode):
                    raise GitHubClientError(f"symlink zip entry rejected: {info.filename!r}")
                if info.is_dir():
                    continue

                chunks: list[bytes] = []
                try:
                    with zf.open(info, "r") as member:
                        while True:
                            remaining = self._max_uncompressed_bytes - total_uncompressed
                            read_size = min(_ZIP_READ_CHUNK_BYTES, remaining + 1)
                            chunk = member.read(read_size)
                            if not chunk:
                                break
                            total_uncompressed += len(chunk)
                            if total_uncompressed > self._max_uncompressed_bytes:
                                raise GitHubClientError(
                                    "workflow log zip exceeds uncompressed size cap "
                                    f"({self._max_uncompressed_bytes} bytes)"
                                )
                            chunks.append(chunk)
                except (
                    zipfile.BadZipFile,
                    zlib.error,
                    RuntimeError,
                    EOFError,
                    NotImplementedError,
                ) as exc:
                    raise GitHubClientError(
                        self._redact(f"invalid or encrypted zip entry {info.filename!r}: {exc}")
                    ) from exc

                text = b"".join(chunks).decode("utf-8", errors="replace")
                formatted = f"=== {info.filename} ===\n{text}"
                if any(marker in text for marker in _PRIORITY_MARKERS):
                    priority_parts.append(formatted)
                else:
                    other_parts.append(formatted)

        return "\n\n".join(priority_parts + other_parts)

    async def fetch_workflow_run_logs(self, repo_full_name: str, workflow_run_id: int) -> str:
        repo = validate_repo_full_name(repo_full_name)
        run_id = _validate_workflow_run_id(workflow_run_id)

        url = f"{self._api_base_url}/repos/{repo}/actions/runs/{run_id}/logs"
        headers = self._api_headers()
        crossed_origin = False

        for hop in range(self._max_redirects + 1):
            self._http.cookies.clear()
            try:
                async with self._http.stream("GET", url, headers=headers) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        if hop >= self._max_redirects:
                            raise GitHubClientError(
                                f"too many redirects fetching logs (>{self._max_redirects})"
                            )
                        location = resp.headers.get("location")
                        if not location:
                            raise GitHubClientError("redirect response missing Location header")
                        url = self._validate_redirect_url(url, location)
                        headers, crossed_origin = self._redirect_headers(
                            url, crossed_origin=crossed_origin
                        )
                        continue

                    if resp.status_code in (404, 410):
                        err_bytes = await self._read_bounded_raw(
                            resp,
                            max_bytes=_MAX_ERROR_BODY_BYTES,
                            label="log error response",
                            truncate_ok=True,
                        )
                        body = self._redact(err_bytes.decode("utf-8", errors="replace"))[:200]
                        raise GitHubClientError(
                            f"workflow run logs unavailable (HTTP {resp.status_code}): {body}",
                            status_code=resp.status_code,
                        )

                    if resp.status_code != 200:
                        err_bytes = await self._read_bounded_raw(
                            resp,
                            max_bytes=_MAX_ERROR_BODY_BYTES,
                            label="log error response",
                            truncate_ok=True,
                        )
                        body = self._redact(err_bytes.decode("utf-8", errors="replace"))[:200]
                        raise GitHubClientError(
                            f"failed to fetch workflow run logs (HTTP {resp.status_code}): {body}",
                            status_code=resp.status_code,
                        )

                    buf = await self._read_bounded_raw(
                        resp,
                        max_bytes=self._max_compressed_bytes,
                        label="workflow log archive (compressed)",
                    )
                    return self._extract_zip_logs(buf)
            except httpx.HTTPError as exc:
                raise GitHubClientError(
                    self._redact(f"HTTP error fetching workflow run logs: {exc}")
                ) from exc

        raise GitHubClientError(f"too many redirects fetching logs (>{self._max_redirects})")

    async def get_default_branch(self, repo_full_name: str) -> str:
        repo = validate_repo_full_name(repo_full_name)
        url = f"{self._api_base_url}/repos/{repo}"
        status_code, text = await self._api_request("GET", url)

        if status_code != 200:
            raise GitHubClientError(
                f"failed to fetch repository metadata (HTTP {status_code}): "
                f"{self._redact(text)[:200]}",
                status_code=status_code,
            )
        data = self._parse_json_body(text, context="repository metadata")
        branch = data.get("default_branch") if isinstance(data, dict) else None
        if not isinstance(branch, str) or not branch:
            raise GitHubClientError("repository metadata missing default_branch")
        return validate_branch_name(branch)

    def _assert_no_escaping_symlinks(self, root: Path) -> None:
        resolved_root = root.resolve()
        for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
            if ".git" in dirnames:
                dirnames.remove(".git")
            current = Path(dirpath)
            for name in (*dirnames, *filenames):
                entry = current / name
                if entry.is_symlink():
                    target = entry.resolve(strict=False)
                    if not target.is_relative_to(resolved_root):
                        raise GitHubClientError(
                            f"cloned repository contains escaping symlink: {entry}"
                        )

    def _assert_clean_git_config(self, repo_dir: Path) -> None:
        config_path = repo_dir / ".git" / "config"
        if not config_path.is_file():
            raise GitHubClientError("cloned repository missing .git/config")
        content = config_path.read_text(encoding="utf-8", errors="replace")
        if self._token and self._token in content:
            raise GitHubClientError("token leaked into .git/config", code="SECURITY_VIOLATION")
        if self._b64_token and self._b64_token in content:
            raise GitHubClientError(
                "encoded token leaked into .git/config", code="SECURITY_VIOLATION"
            )

    def clone_at_commit_sync(self, repo_full_name: str, commit_sha: str, dest_dir: Path) -> Path:
        repo = validate_repo_full_name(repo_full_name)
        sha = validate_commit_sha(commit_sha)
        remote_url = self._remote_url(repo)
        dest_dir.mkdir(parents=True, exist_ok=True)
        env = self._git_env(remote_url)

        self._run_git(["init"], cwd=dest_dir, env=env)
        self._run_git(["remote", "add", "origin", remote_url], cwd=dest_dir, env=env)

        fetched = False
        last_err = ""
        for fetch_args in (
            ["fetch", "--depth", "2", "origin", sha],
            ["fetch", "--depth", "1", "origin", sha],
            ["fetch", "origin", sha],
        ):
            proc = self._run_git(fetch_args, cwd=dest_dir, env=env, check=False)
            if proc.returncode == 0:
                fetched = True
                break
            last_err = (proc.stderr or proc.stdout or "").strip()

        if not fetched:
            raise GitHubClientError(
                self._redact(f"failed to fetch commit {sha}: {last_err}"),
                code="GIT_ERROR",
            )

        self._run_git(["checkout", "--detach", sha], cwd=dest_dir, env=env)
        head = self._run_git(["rev-parse", "HEAD"], cwd=dest_dir, env=env).stdout.strip()
        if head != sha:
            raise GitHubClientError(f"HEAD mismatch after clone: expected {sha}, got {head}")

        self._assert_no_escaping_symlinks(dest_dir)
        self._assert_clean_git_config(dest_dir)
        return dest_dir

    async def clone_at_commit(self, repo_full_name: str, commit_sha: str, dest_dir: Path) -> Path:
        return await asyncio.to_thread(
            self.clone_at_commit_sync, repo_full_name, commit_sha, dest_dir
        )

    def _stage_commit_and_push_sync(
        self,
        *,
        repo_full_name: str,
        workspace_path: Path,
        branch_name: str,
        title: str,
        allowlisted_paths: Sequence[str],
        unified_diff: str,
    ) -> None:
        paths = _extract_diff_paths(unified_diff)
        if not paths:
            raise GitHubClientError("unified_diff contains no file paths to stage")

        ws_root = workspace_path.resolve()
        for rel_path in paths:
            try:
                validate_repo_path(ws_root, rel_path, allowlisted_paths)
            except PatchError as exc:
                raise GitHubClientError(
                    self._redact(f"{exc.code}: {exc.message}"),
                    code=exc.code,
                ) from exc

        remote_url = self._remote_url(repo_full_name)
        env = self._git_env(remote_url)
        self._run_git(["add", "--", *paths], cwd=ws_root, env=env)
        self._run_git(
            [
                "-c",
                f"user.name={_BOT_NAME}",
                "-c",
                f"user.email={_BOT_EMAIL}",
                "commit",
                "-m",
                title,
            ],
            cwd=ws_root,
            env=env,
        )
        self._run_git(
            ["push", "origin", f"HEAD:refs/heads/{branch_name}"],
            cwd=ws_root,
            env=env,
        )
        self._assert_clean_git_config(ws_root)

    async def _find_open_pr(
        self, repo: str, owner: str, branch_name: str
    ) -> dict[str, object] | None:
        head_filter = quote(f"{owner}:{branch_name}", safe=":/")
        url = f"{self._api_base_url}/repos/{repo}/pulls?head={head_filter}&state=open"
        status_code, text = await self._api_request("GET", url)
        if status_code != 200:
            raise GitHubClientError(
                f"failed to list open pull requests (HTTP {status_code}): "
                f"{self._redact(text)[:200]}",
                status_code=status_code,
            )
        items = self._parse_json_body(text, context="pull requests list")
        if not isinstance(items, list):
            raise GitHubClientError("unexpected pull requests response payload")
        if items and isinstance(items[0], dict):
            return items[0]
        return None

    def _parse_pr_result(
        self,
        pr_data: dict[str, object],
        *,
        branch_name: str,
        reused: bool,
        branch_reused: bool,
    ) -> DraftPRResult:
        pr_url = pr_data.get("html_url")
        pr_number = pr_data.get("number")
        if not isinstance(pr_url, str) or not pr_url:
            raise GitHubClientError("pull request response missing html_url")
        if isinstance(pr_number, bool) or not isinstance(pr_number, int):
            raise GitHubClientError("pull request response missing integer number")
        return DraftPRResult(
            branch_name=branch_name,
            pr_url=pr_url,
            pr_number=pr_number,
            reused=reused,
            branch_reused=branch_reused,
        )

    async def open_or_reuse_draft_pr(
        self,
        repo_full_name: str,
        workspace_path: Path,
        branch_name: str,
        base_branch: str,
        title: str,
        body: str,
        allowlisted_paths: Sequence[str],
        unified_diff: str,
    ) -> DraftPRResult:
        repo = validate_repo_full_name(repo_full_name)
        branch = validate_branch_name(branch_name)
        base = validate_branch_name(base_branch)
        owner = repo.split("/", 1)[0]

        ref_url = f"{self._api_base_url}/repos/{repo}/git/ref/heads/{branch}"
        ref_status, ref_text = await self._api_request("GET", ref_url)

        if ref_status == 200:
            branch_reused = True
        elif ref_status == 404:
            branch_reused = False
            await asyncio.to_thread(
                self._stage_commit_and_push_sync,
                repo_full_name=repo,
                workspace_path=workspace_path,
                branch_name=branch,
                title=title,
                allowlisted_paths=allowlisted_paths,
                unified_diff=unified_diff,
            )
        else:
            raise GitHubClientError(
                f"failed to check remote branch (HTTP {ref_status}): "
                f"{self._redact(ref_text)[:200]}",
                status_code=ref_status,
            )

        existing = await self._find_open_pr(repo, owner, branch)
        if existing is not None:
            return self._parse_pr_result(
                existing,
                branch_name=branch,
                reused=True,
                branch_reused=branch_reused,
            )

        pulls_url = f"{self._api_base_url}/repos/{repo}/pulls"
        payload = {
            "title": title,
            "head": branch,
            "base": base,
            "body": body,
            "draft": True,
        }
        create_status, create_text = await self._api_request("POST", pulls_url, json_body=payload)

        if create_status in (200, 201):
            data = self._parse_json_body(create_text, context="create pull request")
            if not isinstance(data, dict):
                raise GitHubClientError("unexpected create pull request response payload")
            return self._parse_pr_result(
                data,
                branch_name=branch,
                reused=False,
                branch_reused=branch_reused,
            )

        if create_status == 422 and "already exists" in create_text.lower():
            raced = await self._find_open_pr(repo, owner, branch)
            if raced is not None:
                return self._parse_pr_result(
                    raced,
                    branch_name=branch,
                    reused=True,
                    branch_reused=branch_reused,
                )

        raise GitHubClientError(
            f"failed to create draft pull request (HTTP {create_status}): "
            f"{self._redact(create_text)[:200]}",
            status_code=create_status,
        )
