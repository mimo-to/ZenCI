import errno
import os
import stat
import subprocess
import uuid
from collections.abc import Sequence
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from zenci.schemas import PatchErrorCode, PatchProposal

_DENIED_DIRS = frozenset({"tests", ".github", ".git"})
_DENIED_EXACT_NAMES = frozenset(
    {
        "conftest.py",
        "pytest.toml",
        ".pytest.toml",
        "pyproject.toml",
        "pytest.ini",
        "setup.cfg",
        "setup.py",
        "tox.ini",
        "sitecustomize.py",
        "usercustomize.py",
    }
)
_DENIED_NAME_PATTERNS = ("test_*.py", "*_test.py", "*.pth")

_GIT_DIFF_ARGS = (
    "git",
    "-c",
    "core.pager=cat",
    "-c",
    "core.autocrlf=false",
    "diff",
    "--no-color",
    "--src-prefix=a/",
    "--dst-prefix=b/",
    "--no-ext-diff",
    "--unified=3",
)


class PatchError(Exception):
    def __init__(
        self,
        code: PatchErrorCode,
        message: str,
        file_path: str | None = None,
        match_count: int | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.file_path = file_path
        self.match_count = match_count
        self.retryable = retryable


_GIT_OVERRIDE_ENV_KEYS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in _GIT_OVERRIDE_ENV_KEYS:
        env.pop(key, None)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    return env


def _write_temp_file(target_path: Path, data: bytes, mode: int) -> Path:
    tmp_path = target_path.parent / f".zenci-tmp-{uuid.uuid4().hex}"
    fd = os.open(tmp_path, os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode)
    f = None
    try:
        f = os.fdopen(fd, "wb")
        os.fchmod(f.fileno(), mode)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        f.close()
        f = None
    except BaseException:
        try:
            if f is not None:
                f.close()
            else:
                os.close(fd)
        except OSError:
            pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return tmp_path


def _check_segments(raw_path: str, file_path: str) -> tuple[str, ...]:
    if not raw_path or "\x00" in raw_path or "\\" in raw_path:
        raise PatchError(
            "SECURITY_VIOLATION",
            f"invalid characters in path: {file_path!r}",
            file_path=file_path,
            retryable=False,
        )
    if raw_path.startswith("/") or raw_path.endswith("/"):
        raise PatchError(
            "SECURITY_VIOLATION",
            f"path must be relative without leading or trailing slash: {file_path!r}",
            file_path=file_path,
            retryable=False,
        )
    parts = tuple(raw_path.split("/"))
    for seg in parts:
        if not seg or seg in (".", "..") or seg.startswith("."):
            raise PatchError(
                "SECURITY_VIOLATION",
                f"disallowed path segment {seg!r} in {file_path!r}",
                file_path=file_path,
                retryable=False,
            )
    return parts


def _check_policy(
    rel_str: str, parts: tuple[str, ...], allowlisted_paths: Sequence[str], file_path: str
) -> None:
    for seg in parts:
        if seg in _DENIED_DIRS or seg.startswith("."):
            raise PatchError(
                "SECURITY_VIOLATION",
                f"path targets denied segment {seg!r}: {file_path!r}",
                file_path=file_path,
                retryable=False,
            )
    name = parts[-1]
    if name in _DENIED_EXACT_NAMES or any(fnmatchcase(name, pat) for pat in _DENIED_NAME_PATTERNS):
        raise PatchError(
            "SECURITY_VIOLATION",
            f"path targets denied filename {name!r}: {file_path!r}",
            file_path=file_path,
            retryable=False,
        )
    posix_rel = PurePosixPath(rel_str)
    if not any(pat.strip() and posix_rel.full_match(pat) for pat in allowlisted_paths):
        raise PatchError(
            "SECURITY_VIOLATION",
            f"path is not in allowlisted_paths: {file_path!r}",
            file_path=file_path,
            retryable=False,
        )


def _validate_edit_path(ws_root: Path, file_path: str, allowlisted_paths: Sequence[str]) -> Path:
    parts = _check_segments(file_path, file_path)
    _check_policy(file_path, parts, allowlisted_paths, file_path)

    cur = ws_root
    for seg in parts:
        cur = cur / seg
        if cur.is_symlink():
            raise PatchError(
                "SECURITY_VIOLATION",
                f"symlink not allowed in path: {file_path!r}",
                file_path=file_path,
                retryable=False,
            )

    resolved = (ws_root / file_path).resolve()
    if resolved == ws_root or not resolved.is_relative_to(ws_root):
        raise PatchError(
            "SECURITY_VIOLATION",
            f"resolved path escapes workspace: {file_path!r}",
            file_path=file_path,
            retryable=False,
        )
    rel_resolved = resolved.relative_to(ws_root).as_posix()
    resolved_parts = _check_segments(rel_resolved, file_path)
    _check_policy(rel_resolved, resolved_parts, allowlisted_paths, file_path)
    return resolved


def validate_repo_path(workspace: Path, file_path: str, allowlisted_paths: Sequence[str]) -> Path:
    return _validate_edit_path(workspace.resolve(), file_path, allowlisted_paths)


def _normalize_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _reset_workspace(ws_root: Path) -> None:
    env = _git_env()
    for cmd in (("git", "reset", "--hard", "HEAD"), ("git", "clean", "-ffdx")):
        try:
            proc = subprocess.run(
                cmd,
                cwd=ws_root,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise PatchError(
                "GIT_RESET_FAILED",
                f"{' '.join(cmd)} failed: {exc}",
                retryable=False,
            ) from exc
        if proc.returncode != 0:
            raise PatchError(
                "GIT_RESET_FAILED",
                f"{' '.join(cmd)} failed ({proc.returncode}): {proc.stderr.strip()}",
                retryable=False,
            )


def _read_regular_utf8(target: Path, file_path: str) -> tuple[bytes, int, str]:
    try:
        st = os.lstat(target)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise PatchError(
            "FILE_MISSING",
            f"file does not exist: {file_path!r}",
            file_path=file_path,
            retryable=True,
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise PatchError(
            "SECURITY_VIOLATION",
            f"symlink not allowed in path: {file_path!r}",
            file_path=file_path,
            retryable=False,
        )
    if not stat.S_ISREG(st.st_mode):
        raise PatchError(
            "FILE_MISSING",
            f"path is not a regular file: {file_path!r}",
            file_path=file_path,
            retryable=True,
        )

    try:
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PatchError(
                "SECURITY_VIOLATION",
                f"symlink not allowed in path: {file_path!r}",
                file_path=file_path,
                retryable=False,
            ) from exc
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EISDIR):
            raise PatchError(
                "FILE_MISSING",
                f"file is not accessible as a regular file: {file_path!r}",
                file_path=file_path,
                retryable=True,
            ) from exc
        raise

    with os.fdopen(fd, "rb") as f:
        fst = os.fstat(f.fileno())
        if not stat.S_ISREG(fst.st_mode):
            raise PatchError(
                "FILE_MISSING",
                f"path is not a regular file: {file_path!r}",
                file_path=file_path,
                retryable=True,
            )
        raw = f.read()
        mode = stat.S_IMODE(fst.st_mode)

    if b"\x00" in raw:
        raise PatchError(
            "INVALID_ENCODING",
            f"file contains NUL bytes: {file_path!r}",
            file_path=file_path,
            retryable=True,
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchError(
            "INVALID_ENCODING",
            f"file is not valid UTF-8: {file_path!r}: {exc}",
            file_path=file_path,
            retryable=True,
        ) from exc
    return raw, mode, _normalize_lf(text)


def _count_overlapping(haystack: str, needle: str) -> tuple[int, int]:
    first = haystack.find(needle)
    if first == -1:
        return 0, -1
    count = 1
    pos = first + 1
    while (idx := haystack.find(needle, pos)) != -1:
        count += 1
        pos = idx + 1
    return count, first


def _rollback_replaced(replaced: list[tuple[Path, bytes, int]]) -> None:
    for target, orig_bytes, orig_mode in reversed(replaced):
        restore_tmp: Path | None = None
        try:
            restore_tmp = _write_temp_file(target, orig_bytes, orig_mode)
            os.replace(restore_tmp, target)
            restore_tmp = None
        except OSError:
            if restore_tmp is not None:
                try:
                    restore_tmp.unlink(missing_ok=True)
                except OSError:
                    pass


def _flush_atomic(
    buffers: dict[Path, str], originals: dict[Path, tuple[bytes, int]]
) -> list[tuple[Path, bytes, int]]:
    staged: list[tuple[Path, Path]] = []
    replaced: list[tuple[Path, bytes, int]] = []
    try:
        for target, content in buffers.items():
            _, mode = originals[target]
            tmp_path = _write_temp_file(target, content.encode("utf-8"), mode)
            staged.append((target, tmp_path))
        while staged:
            target, tmp_path = staged[0]
            os.replace(tmp_path, target)
            staged.pop(0)
            orig_bytes, orig_mode = originals[target]
            replaced.append((target, orig_bytes, orig_mode))
    except BaseException:
        for _, leftover_tmp in staged:
            try:
                leftover_tmp.unlink(missing_ok=True)
            except OSError:
                pass
        _rollback_replaced(replaced)
        raise
    return replaced


def apply_patch(
    workspace: Path,
    proposal: PatchProposal,
    allowlisted_paths: Sequence[str],
    *,
    reset: bool = True,
) -> str:
    if not proposal.edits:
        raise PatchError("EMPTY_PROPOSAL", "proposal contains no edits", retryable=True)
    if not allowlisted_paths or not any(p.strip() for p in allowlisted_paths):
        raise PatchError(
            "SECURITY_VIOLATION",
            "allowlisted_paths must be non-empty",
            retryable=False,
        )

    ws_root = workspace.resolve()
    targets = [
        _validate_edit_path(ws_root, edit.file_path, allowlisted_paths) for edit in proposal.edits
    ]

    if reset:
        _reset_workspace(ws_root)
        # Re-validate after git reset/clean so a symlink committed in HEAD cannot bypass policy.
        targets = [
            _validate_edit_path(ws_root, edit.file_path, allowlisted_paths)
            for edit in proposal.edits
        ]

    originals: dict[Path, tuple[bytes, int]] = {}
    buffers: dict[Path, str] = {}

    for edit, target in zip(proposal.edits, targets, strict=True):
        if target not in buffers:
            raw, mode, text = _read_regular_utf8(target, edit.file_path)
            originals[target] = (raw, mode)
            buffers[target] = text
        search = _normalize_lf(edit.search_block)
        replace = _normalize_lf(edit.replace_block)
        if search == replace:
            raise PatchError(
                "NO_OP_EDIT",
                f"search_block equals replace_block for {edit.file_path!r}",
                file_path=edit.file_path,
                retryable=True,
            )
        content = buffers[target]
        count, first = _count_overlapping(content, search)
        if count == 0:
            raise PatchError(
                "SEARCH_NOT_FOUND",
                f"search_block not found in {edit.file_path!r}",
                file_path=edit.file_path,
                match_count=0,
                retryable=True,
            )
        if count >= 2:
            raise PatchError(
                "AMBIGUOUS_MATCH",
                f"search_block matched {count} times in {edit.file_path!r}",
                file_path=edit.file_path,
                match_count=count,
                retryable=True,
            )
        buffers[target] = content[:first] + replace + content[first + len(search) :]

    replaced = _flush_atomic(buffers, originals)

    try:
        diff_proc = subprocess.run(
            _GIT_DIFF_ARGS,
            cwd=ws_root,
            env=_git_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if diff_proc.returncode != 0:
            raise RuntimeError(
                f"git diff failed ({diff_proc.returncode}): {diff_proc.stderr.strip()}"
            )
    except BaseException:
        _rollback_replaced(replaced)
        raise
    return diff_proc.stdout
