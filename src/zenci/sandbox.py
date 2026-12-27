import logging
import math
import os
import shutil
import stat
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Any, Literal

from zenci.config import Settings
from zenci.schemas import _STDERR_TAIL_MAX_BYTES, _STDOUT_TAIL_MAX_BYTES, SandboxRunResult

_logger = logging.getLogger(__name__)
_IMMUTABLE_CONFIG_FILES = (
    "conftest.py",
    "pytest.toml",
    ".pytest.toml",
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
    "setup.py",
    "tox.ini",
)
_IMMUTABLE_ENTRIES = ("tests", *_IMMUTABLE_CONFIG_FILES)
_LOG_DRAIN_TIMEOUT_S = 5.0
_LOG_READ_CHUNK_BYTES = 4_096
_DOCKER_CONTROL_TIMEOUT_S = 15.0
_RM_RACE_MARKERS = ("No such container", "is not running", "already in progress")


def _ensure_disjoint(
    workspace: Path, other: Path, *, label: str = "snapshot_dir"
) -> tuple[Path, Path]:
    ws = workspace.resolve()
    target = other.resolve()
    if target.is_relative_to(ws) or ws.is_relative_to(target):
        raise ValueError(f"{label} must be strictly outside workspace and vice versa")
    return ws, target


def _chmod_writable(path: str, *, is_dir: bool) -> None:
    try:
        st = os.lstat(path)
        if not stat.S_ISLNK(st.st_mode):
            extra = 0o700 if is_dir else 0o600
            os.chmod(path, stat.S_IMODE(st.st_mode) | extra)
    except OSError:
        pass


def _remove_entry(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        root_str = str(path.resolve())

        def _onexc(func: Callable[..., Any], target: str, exc: BaseException) -> None:
            if not isinstance(exc, PermissionError):
                raise exc
            target_resolved = os.path.realpath(target)
            if target_resolved != root_str:
                parent = os.path.dirname(target)
                if parent:
                    _chmod_writable(parent, is_dir=True)
            is_dir = False
            try:
                target_st = os.lstat(target)
                if not stat.S_ISLNK(target_st.st_mode):
                    is_dir = stat.S_ISDIR(target_st.st_mode)
                    _chmod_writable(target, is_dir=is_dir)
            except OSError:
                pass
            if func in (os.open, os.scandir, os.listdir):
                # Python 3.13 rmtree reports os.open for unreadable dirs; recurse to delete entries.
                if is_dir:
                    shutil.rmtree(target, onexc=_onexc)
                else:
                    os.unlink(target)
            else:
                func(target)

        shutil.rmtree(path, onexc=_onexc)
        return
    if not stat.S_ISLNK(st.st_mode):
        _chmod_writable(str(path), is_dir=False)
    path.unlink(missing_ok=True)


def _reraise_walk_error(exc: OSError) -> None:
    raise exc


def _copy_regular_file(src: Path, dst: Path) -> None:
    st = os.lstat(src)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"symlink not allowed in immutable entry: {src}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"non-regular file not allowed in immutable entry: {src}")
    shutil.copy2(src, dst)


def _copy_tree_no_symlinks(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(
        src, topdown=True, onerror=_reraise_walk_error, followlinks=False
    ):
        rel_root = Path(root).relative_to(src)
        target_root = dst / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        for name in dirs:
            src_path = Path(root) / name
            if src_path.is_symlink():
                raise ValueError(f"symlink not allowed in immutable tree: {src_path}")
            (target_root / name).mkdir(exist_ok=True)
        for name in files:
            _copy_regular_file(Path(root) / name, target_root / name)


def _copy_immutable_entry(src: Path, dst: Path) -> None:
    try:
        st = os.lstat(src)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"symlink not allowed in immutable entry: {src}")
    if stat.S_ISDIR(st.st_mode):
        _copy_tree_no_symlinks(src, dst)
    elif stat.S_ISREG(st.st_mode):
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"non-regular file not allowed in immutable entry: {src}")


def capture_snapshot(workspace: Path, snapshot_dir: Path) -> Path:
    ws, snap = _ensure_disjoint(workspace, snapshot_dir)
    if not ws.is_dir():
        raise ValueError(f"workspace does not exist or is not a directory: {workspace}")

    if snap.exists() or snap.is_symlink():
        _remove_entry(snap)
    snap.mkdir(parents=True, exist_ok=True)

    for rel_name in _IMMUTABLE_ENTRIES:
        _copy_immutable_entry(ws / rel_name, snap / rel_name)
    return snap


def _prepare_readable_workspace(workspace: Path) -> None:
    def _chmod_if_non_symlink(path: Path) -> None:
        try:
            st = os.lstat(path)
        except OSError:
            return
        if stat.S_ISLNK(st.st_mode):
            return
        mode = stat.S_IMODE(st.st_mode)
        if stat.S_ISDIR(st.st_mode):
            target_mode = mode | 0o555
        elif stat.S_ISREG(st.st_mode):
            target_mode = mode | 0o444 | (0o111 if (mode & 0o111) else 0)
        else:
            return
        if target_mode != mode:
            os.chmod(path, target_mode)

    _chmod_if_non_symlink(workspace)
    for root, dirs, files in os.walk(workspace, topdown=True, followlinks=False):
        root_path = Path(root)
        for name in dirs:
            _chmod_if_non_symlink(root_path / name)
        for name in files:
            _chmod_if_non_symlink(root_path / name)


def _decode_bounded_tail(raw: bytes, max_bytes: int) -> str:
    text = raw[-max_bytes:].decode("utf-8", errors="replace")
    # Replacing orphaned leading UTF-8 continuation bytes with U+FFFD (3 bytes) can push
    # the encoded length above max_bytes.
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    excess = len(encoded) - max_bytes
    for i, ch in enumerate(text):
        excess -= len(ch.encode("utf-8"))
        if excess <= 0:
            return text[i + 1 :]
    return ""


def _drain_stream_tail(
    stream: IO[bytes] | None, max_bytes: int, out: bytearray, lock: threading.Lock
) -> None:
    if stream is None:
        return
    try:
        while chunk := stream.read(_LOG_READ_CHUNK_BYTES):
            with lock:
                if len(chunk) >= max_bytes:
                    out[:] = chunk[-max_bytes:]
                else:
                    out.extend(chunk)
                    if len(out) > max_bytes:
                        del out[:-max_bytes]
    finally:
        stream.close()


def _capture_container_logs(container_name: str) -> tuple[str, str]:
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    stdout_lock = threading.Lock()
    stderr_lock = threading.Lock()
    proc = subprocess.Popen(
        ["docker", "logs", container_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    t_out = threading.Thread(
        target=_drain_stream_tail,
        args=(proc.stdout, _STDOUT_TAIL_MAX_BYTES, stdout_buf, stdout_lock),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_stream_tail,
        args=(proc.stderr, _STDERR_TAIL_MAX_BYTES, stderr_buf, stderr_lock),
        daemon=True,
    )
    t_out.start()
    t_err.start()
    try:
        proc.wait(timeout=_LOG_DRAIN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
    with stdout_lock:
        raw_out = bytes(stdout_buf)
    with stderr_lock:
        raw_err = bytes(stderr_buf)
    return (
        _decode_bounded_tail(raw_out, _STDOUT_TAIL_MAX_BYTES),
        _decode_bounded_tail(raw_err, _STDERR_TAIL_MAX_BYTES),
    )


def _remove_container(container_name: str) -> None:
    proc = subprocess.run(
        ["docker", "rm", "-f", container_name],
        capture_output=True,
        text=True,
        timeout=_DOCKER_CONTROL_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0 and not any(m in proc.stderr for m in _RM_RACE_MARKERS):
        _logger.warning(
            "docker rm -f %s failed (%d): %s", container_name, proc.returncode, proc.stderr.strip()
        )


def _docker_flags(container_name: str, workspace: Path, settings: Settings) -> list[str]:
    return [
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--user",
        "10001:10001",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size={settings.sandbox_tmpfs_size},mode=1777",
        f"--memory={settings.sandbox_memory}",
        f"--memory-swap={settings.sandbox_memory}",
        f"--cpus={settings.sandbox_cpus}",
        f"--pids-limit={settings.sandbox_pids_limit}",
        "--log-opt",
        "max-size=2m",
        "--log-opt",
        "max-file=1",
        "-e",
        "PYTHONPATH=/workspace/src",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-v",
        f"{workspace.resolve()}:/workspace:ro",
    ]


def _resolve_timeout(timeout_s: float | None, default_s: float) -> float:
    effective = default_s if timeout_s is None else timeout_s
    if not math.isfinite(effective) or effective <= 0:
        raise ValueError(f"timeout_s must be a positive finite number, got {effective!r}")
    return effective


def _run_container(
    workspace: Path,
    command: Sequence[str],
    *,
    settings: Settings,
    suite_type: Literal["public", "hidden", "raw"],
    timeout_s: float,
) -> SandboxRunResult:
    if not command:
        raise ValueError("command must be non-empty")
    ws = workspace.resolve()
    if not ws.is_dir():
        raise ValueError(f"workspace does not exist or is not a directory: {workspace}")

    _prepare_readable_workspace(ws)
    container_name = f"zenci-sbx-{uuid.uuid4().hex}"
    flags = _docker_flags(container_name, ws, settings)
    create_cmd = ["docker", "create", *flags, settings.sandbox_image, *command]

    timed_out = False
    oom_killed = False
    exit_code = -1
    boot_ms = 0
    execution_ms = 0
    stdout_tail = ""
    stderr_tail = ""

    try:
        t_boot_start = time.monotonic()
        create_proc = subprocess.run(
            create_cmd,
            capture_output=True,
            text=True,
            timeout=_DOCKER_CONTROL_TIMEOUT_S,
            check=False,
        )
        if create_proc.returncode != 0:
            raise RuntimeError(
                f"docker create failed ({create_proc.returncode}): {create_proc.stderr.strip()}"
            )
        start_proc = subprocess.run(
            ["docker", "start", container_name],
            capture_output=True,
            text=True,
            timeout=_DOCKER_CONTROL_TIMEOUT_S,
            check=False,
        )
        if start_proc.returncode != 0:
            raise RuntimeError(
                f"docker start failed ({start_proc.returncode}): {start_proc.stderr.strip()}"
            )
        boot_ms = max(0, int((time.monotonic() - t_boot_start) * 1000))

        t_wait_start = time.monotonic()
        try:
            wait_proc = subprocess.run(
                ["docker", "wait", container_name],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            execution_ms = max(0, int((time.monotonic() - t_wait_start) * 1000))
            wait_out = wait_proc.stdout.strip()
            if wait_proc.returncode == 0 and wait_out:
                try:
                    exit_code = int(wait_out.splitlines()[-1].strip())
                except ValueError:
                    pass
        except subprocess.TimeoutExpired:
            execution_ms = max(0, int((time.monotonic() - t_wait_start) * 1000))
            timed_out = True
            subprocess.run(
                ["docker", "kill", container_name],
                capture_output=True,
                text=True,
                timeout=_DOCKER_CONTROL_TIMEOUT_S,
                check=False,
            )
            try:
                subprocess.run(
                    ["docker", "wait", container_name],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                pass

        inspect_proc = subprocess.run(
            [
                "docker",
                "inspect",
                "--format",
                "{{.State.OOMKilled}} {{.State.ExitCode}}",
                container_name,
            ],
            capture_output=True,
            text=True,
            timeout=_DOCKER_CONTROL_TIMEOUT_S,
            check=False,
        )
        if inspect_proc.returncode == 0:
            parts = inspect_proc.stdout.strip().split()
            if len(parts) == 2:
                oom_killed = parts[0] == "true"
                try:
                    exit_code = int(parts[1])
                except ValueError:
                    pass

        stdout_tail, stderr_tail = _capture_container_logs(container_name)
    finally:
        _remove_container(container_name)

    passed = exit_code == 0 and not timed_out and not oom_killed
    return SandboxRunResult(
        passed=passed,
        exit_code=exit_code,
        suite_type=suite_type,
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
        boot_ms=boot_ms,
        execution_ms=execution_ms,
        timed_out=timed_out,
        oom_killed=oom_killed,
    )


def _restore_snapshot(ws: Path, snap: Path) -> None:
    if not snap.is_dir():
        raise ValueError(f"snapshot_dir does not exist or is not a directory: {snap}")
    for rel_name in _IMMUTABLE_ENTRIES:
        target = ws / rel_name
        _remove_entry(target)
        _copy_immutable_entry(snap / rel_name, target)


def run_in_sandbox(
    workspace: Path,
    snapshot_dir: Path,
    *,
    settings: Settings,
    suite_type: Literal["public", "hidden"] = "public",
    hidden_tests_dir: Path | None = None,
    pytest_args: Sequence[str] = (),
    timeout_s: float | None = None,
) -> SandboxRunResult:
    if suite_type not in ("public", "hidden"):
        raise ValueError(f"suite_type must be 'public' or 'hidden', got {suite_type!r}")
    ws, snap = _ensure_disjoint(workspace, snapshot_dir)
    if not ws.is_dir():
        raise ValueError(f"workspace does not exist or is not a directory: {workspace}")
    effective_timeout = _resolve_timeout(timeout_s, settings.sandbox_timeout_s)

    hidden_resolved: Path | None = None
    if suite_type == "hidden":
        if hidden_tests_dir is None or not hidden_tests_dir.is_dir():
            raise ValueError(
                "hidden_tests_dir must be an existing directory for suite_type='hidden'"
            )
        _, hidden_resolved = _ensure_disjoint(ws, hidden_tests_dir, label="hidden_tests_dir")

    _restore_snapshot(ws, snap)

    pytest_base = ["pytest", "-o", "cache_dir=/tmp/pytest_cache", "--basetemp=/tmp/pytest_tmp"]
    if suite_type == "public":
        command = [*pytest_base, *(pytest_args or ("-q",))]
        return _run_container(
            ws,
            command,
            settings=settings,
            suite_type="public",
            timeout_s=effective_timeout,
        )

    assert hidden_resolved is not None
    tests_dir = ws / "tests"
    hidden_target = tests_dir / "hidden"
    if hidden_target.exists() or hidden_target.is_symlink():
        raise ValueError("repo already contains tests/hidden/")

    created_tests_dir = not tests_dir.exists()
    injected = False
    try:
        tests_dir.mkdir(parents=True, exist_ok=True)
        _copy_tree_no_symlinks(hidden_resolved, hidden_target)
        injected = True
        command = [*pytest_base, "tests/hidden", "-q", "--import-mode=importlib"]
        return _run_container(
            ws,
            command,
            settings=settings,
            suite_type="hidden",
            timeout_s=effective_timeout,
        )
    finally:
        if injected or hidden_target.exists() or hidden_target.is_symlink():
            _remove_entry(hidden_target)
        if created_tests_dir and tests_dir.is_dir():
            try:
                tests_dir.rmdir()
            except OSError:
                pass


def run_raw_command(
    workspace: Path,
    command: Sequence[str],
    *,
    settings: Settings,
    timeout_s: float | None = None,
) -> SandboxRunResult:
    effective_timeout = _resolve_timeout(timeout_s, settings.isolation_timeout_s)
    return _run_container(
        workspace,
        command,
        settings=settings,
        suite_type="raw",
        timeout_s=effective_timeout,
    )
