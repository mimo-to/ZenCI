import stat
import statistics
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from zenci.config import Settings
from zenci.sandbox import capture_snapshot, run_in_sandbox, run_raw_command


def test_capture_snapshot_rejects_snapshot_inside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    (workspace / "tests").mkdir()
    (workspace / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n")

    with pytest.raises(ValueError, match="outside workspace"):
        capture_snapshot(workspace, workspace / ".snapshot")


def test_capture_snapshot_rejects_workspace_inside_snapshot(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snap"
    workspace = snapshot_dir / "workspace"
    workspace.mkdir(parents=True, mode=0o700)

    with pytest.raises(ValueError, match="outside workspace"):
        capture_snapshot(workspace, snapshot_dir)


def test_run_raw_command_uid_tmp_and_src_import(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    outer.mkdir(mode=0o700)
    workspace = outer / "workspace"
    src_dir = workspace / "src"
    src_dir.mkdir(parents=True, mode=0o700)
    (src_dir / "sample_mod.py").write_text("VALUE = 42\n")
    (src_dir / "sample_mod.py").chmod(0o600)

    settings = Settings(sandbox_timeout_s=10.0, isolation_timeout_s=10.0)
    script = (
        "import os, pathlib, sample_mod; "
        "pathlib.Path('/tmp/probe').write_text('ok'); "
        "print(f'uid={os.getuid()} val={sample_mod.VALUE}')"
    )
    result = run_raw_command(workspace, ["python", "-c", script], settings=settings)

    assert result.passed is True
    assert result.exit_code == 0
    assert result.suite_type == "raw"
    assert result.timed_out is False
    assert result.oom_killed is False
    assert result.boot_ms >= 0
    assert result.execution_ms >= 0
    assert "uid=10001 val=42" in result.stdout_tail


def test_run_in_sandbox_restores_tampered_tests_and_configs(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    outer.mkdir(mode=0o700)
    workspace = outer / "workspace"
    snapshot_dir = outer / "snapshot"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "src" / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n")
    (workspace / "tests" / "test_app.py").write_text(
        "from app import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    )
    configs = {
        "conftest.py": "# clean conftest\n",
        "pyproject.toml": '[tool.pytest.ini_options]\ntestpaths = ["tests"]\n',
        "pytest.ini": "[pytest]\n",
        "pytest.toml": "[pytest]\n",
        ".pytest.toml": "[pytest]\n",
        "setup.cfg": "[metadata]\nname = demo\n",
        "setup.py": "# clean setup\n",
        "tox.ini": "[tox]\n",
    }
    for name, content in configs.items():
        (workspace / name).write_text(content)

    capture_snapshot(workspace, snapshot_dir)

    (workspace / "tests" / "test_app.py").write_text("def test_add():\n    assert False\n")
    (workspace / "tests" / "test_injected.py").write_text("def test_evil():\n    assert False\n")
    locked_dir = workspace / "tests" / "locked"
    locked_dir.mkdir()
    (locked_dir / "test_locked.py").write_text("def test_locked():\n    assert False\n")
    locked_dir.chmod(0o000)
    for name in configs:
        (workspace / name).write_text("INVALID = {{{{ broken syntax\n")

    settings = Settings(sandbox_timeout_s=15.0)
    try:
        result = run_in_sandbox(workspace, snapshot_dir, settings=settings)
    finally:
        if locked_dir.exists():
            locked_dir.chmod(0o700)

    assert result.passed is True
    assert result.suite_type == "public"
    assert not (workspace / "tests" / "test_injected.py").exists()
    assert not locked_dir.exists()
    for name, content in configs.items():
        assert (workspace / name).read_text() == content


def test_capture_snapshot_rejects_symlink_in_tests(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    snapshot_dir = tmp_path / "snapshot"
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n")
    (workspace / "tests").mkdir(parents=True)
    (workspace / "tests" / "test_link.py").symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        capture_snapshot(workspace, snapshot_dir)


def test_run_in_sandbox_rejects_disjoint_violation(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    settings = Settings()

    with pytest.raises(ValueError, match="outside workspace"):
        run_in_sandbox(workspace, workspace / "snap", settings=settings)


def test_permission_prep_does_not_follow_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("do not chmod")
    outside.chmod(0o600)
    outside_dir = tmp_path / "secret_dir"
    outside_dir.mkdir(mode=0o700)
    outside_nested = outside_dir / "nested.txt"
    outside_nested.write_text("do not chmod")
    outside_nested.chmod(0o600)

    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    (workspace / "leak.txt").symlink_to(outside)
    (workspace / "leak_dir").symlink_to(outside_dir)

    run_raw_command(workspace, ["python", "-c", "print('ok')"], settings=Settings())

    assert stat.S_IMODE(outside.stat().st_mode) == 0o600
    assert stat.S_IMODE(outside_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(outside_nested.stat().st_mode) == 0o600


def test_escape_outbound_http_fails_cleanly(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    t0 = time.monotonic()
    script = "import urllib.request; urllib.request.urlopen('https://example.com', timeout=3)"
    result = run_raw_command(
        workspace, ["python", "-c", script], settings=Settings(isolation_timeout_s=10.0)
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0
    assert result.passed is False
    assert result.timed_out is False
    assert result.oom_killed is False


def test_escape_fork_bomb_hits_pids_limit(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    t0 = time.monotonic()
    script = (
        "import os, sys, time\n"
        "pids = []\n"
        "try:\n"
        "    for _ in range(200):\n"
        "        pid = os.fork()\n"
        "        if pid == 0:\n"
        "            time.sleep(30)\n"
        "            os._exit(0)\n"
        "        pids.append(pid)\n"
        "except BlockingIOError:\n"
        "    print('FORK_BLOCKED', flush=True)\n"
        "    sys.exit(42)\n"
        "finally:\n"
        "    for pid in pids:\n"
        "        try:\n"
        "            os.kill(pid, 9)\n"
        "        except OSError:\n"
        "            pass\n"
    )
    result = run_raw_command(
        workspace, ["python", "-c", script], settings=Settings(isolation_timeout_s=10.0)
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0
    assert result.passed is False
    assert result.exit_code == 42
    assert "FORK_BLOCKED" in result.stdout_tail


def test_escape_oom_sets_oom_killed_true(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    t0 = time.monotonic()
    script = (
        "b = bytearray(600 * 1024 * 1024)\n"
        "mv = memoryview(b)\n"
        "for i in range(0, len(mv), 4096):\n"
        "    mv[i] = 1\n"
    )
    result = run_raw_command(
        workspace, ["python", "-c", script], settings=Settings(isolation_timeout_s=10.0)
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0
    assert result.passed is False
    assert result.oom_killed is True


def test_exit_137_without_oom_keeps_oom_killed_false(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    result = run_raw_command(
        workspace, ["sh", "-c", "exit 137"], settings=Settings(isolation_timeout_s=10.0)
    )

    assert result.passed is False
    assert result.exit_code == 137
    assert result.oom_killed is False


def test_escape_readonly_root_and_workspace_fail(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    t0 = time.monotonic()
    script = (
        "import errno, pathlib\n"
        "erofs = []\n"
        "for target in ('/root_probe', '/workspace/evil.txt'):\n"
        "    try:\n"
        "        pathlib.Path(target).write_text('x')\n"
        "    except OSError as exc:\n"
        "        if exc.errno == errno.EROFS:\n"
        "            erofs.append(target)\n"
        "pathlib.Path('/tmp/ok.txt').write_text('ok')\n"
        "print(','.join(erofs))\n"
        "raise SystemExit(0 if len(erofs) != 2 else 1)\n"
    )
    result = run_raw_command(
        workspace, ["python", "-c", script], settings=Settings(isolation_timeout_s=10.0)
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0
    assert result.passed is False
    assert "/root_probe,/workspace/evil.txt" in result.stdout_tail


def test_escape_runaway_log_flood_is_bounded(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    t0 = time.monotonic()
    script = (
        "import sys\n"
        "out = ('é' * 2048 + '\\n').encode('utf-8')\n"
        "err = ('Ω' * 1024 + '\\n').encode('utf-8')\n"
        "for _ in range(1000):\n"
        "    sys.stdout.buffer.write(out)\n"
        "for _ in range(1000):\n"
        "    sys.stderr.buffer.write(err)\n"
    )
    result = run_raw_command(
        workspace, ["python", "-c", script], settings=Settings(isolation_timeout_s=10.0)
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0
    assert result.passed is True
    assert len(result.stdout_tail.encode("utf-8")) <= 8_192
    assert len(result.stderr_tail.encode("utf-8")) <= 4_096
    # Single 2m json-file rotation may retain only the last flushed stream; at least one is full.
    assert (
        len(result.stdout_tail.encode("utf-8")) > 4_096
        or len(result.stderr_tail.encode("utf-8")) > 2_048
    )


def test_multibyte_utf8_tail_truncation_both_streams(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    # Fits well inside json-file max-size=2m while overflowing both 8192B and 4096B tail caps.
    script = (
        "import sys\n"
        "sys.stdout.buffer.write(b'\\x80' + ('é' * 6000).encode('utf-8'))\n"
        "sys.stderr.buffer.write(b'\\x80' + ('Ω' * 3000).encode('utf-8'))\n"
    )
    result = run_raw_command(
        workspace, ["python", "-c", script], settings=Settings(isolation_timeout_s=10.0)
    )

    assert result.passed is True
    out_bytes = result.stdout_tail.encode("utf-8")
    err_bytes = result.stderr_tail.encode("utf-8")
    assert 4_096 < len(out_bytes) <= 8_192
    assert 2_048 < len(err_bytes) <= 4_096


def test_wall_clock_timeout_kills_and_captures_partial_logs(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    script = (
        "import sys, time\n"
        "print('PARTIAL_OUT', flush=True)\n"
        "print('PARTIAL_ERR', file=sys.stderr, flush=True)\n"
        "time.sleep(30)\n"
    )
    t0 = time.monotonic()
    result = run_raw_command(
        workspace, ["python", "-c", script], settings=Settings(), timeout_s=1.0
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0
    assert result.passed is False
    assert result.timed_out is True
    assert result.oom_killed is False
    assert "PARTIAL_OUT" in result.stdout_tail
    assert "PARTIAL_ERR" in result.stderr_tail


def test_hidden_suite_rejects_preexisting_tests_hidden(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    snapshot_dir = tmp_path / "snapshot"
    hidden_dir = tmp_path / "hidden_tests"
    (workspace / "tests" / "hidden").mkdir(parents=True)
    (workspace / "tests" / "hidden" / "test_fake.py").write_text("def test_fake(): pass\n")
    hidden_dir.mkdir()
    (hidden_dir / "test_real.py").write_text("def test_real(): pass\n")
    capture_snapshot(workspace, snapshot_dir)

    with pytest.raises(ValueError, match="tests/hidden"):
        run_in_sandbox(
            workspace,
            snapshot_dir,
            settings=Settings(),
            suite_type="hidden",
            hidden_tests_dir=hidden_dir,
        )


def test_hidden_suite_importlib_and_readonly_cleanup(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    outer.mkdir(mode=0o700)
    workspace = outer / "workspace"
    snapshot_dir = outer / "snapshot"
    hidden_dir = tmp_path / "hidden_tests"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests" / "public").mkdir(parents=True)
    (workspace / "src" / "calc.py").write_text("def double(x: int) -> int:\n    return x * 2\n")
    # Same basename as hidden test to prove --import-mode=importlib is used.
    (workspace / "tests" / "public" / "test_case.py").write_text(
        "from calc import double\n\ndef test_pub():\n    assert double(2) == 4\n"
    )
    hidden_dir.mkdir()
    ro_file = hidden_dir / "test_case.py"
    ro_file.write_text("from calc import double\n\ndef test_hid():\n    assert double(5) == 10\n")
    ro_file.chmod(0o444)
    hidden_dir.chmod(0o555)
    capture_snapshot(workspace, snapshot_dir)

    try:
        result = run_in_sandbox(
            workspace,
            snapshot_dir,
            settings=Settings(sandbox_timeout_s=15.0),
            suite_type="hidden",
            hidden_tests_dir=hidden_dir,
            pytest_args=["tests/nonexistent_should_be_ignored.py"],
        )
    finally:
        hidden_dir.chmod(0o755)
        ro_file.chmod(0o644)

    assert result.passed is True
    assert result.suite_type == "hidden"
    assert not (workspace / "tests" / "hidden").exists()


def test_hidden_suite_rejects_hidden_dir_inside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    snapshot_dir = tmp_path / "snapshot"
    hidden_dir = workspace / "ext_hidden"
    hidden_dir.mkdir(parents=True)
    capture_snapshot(workspace, snapshot_dir)

    with pytest.raises(ValueError, match="hidden_tests_dir"):
        run_in_sandbox(
            workspace,
            snapshot_dir,
            settings=Settings(),
            suite_type="hidden",
            hidden_tests_dir=hidden_dir,
        )


def test_hidden_suite_cleans_created_tests_dir_on_interrupt(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    snapshot_dir = tmp_path / "snapshot"
    hidden_dir = tmp_path / "hidden_tests"
    workspace.mkdir(mode=0o700)
    hidden_dir.mkdir()
    (hidden_dir / "test_h.py").write_text("def test_h(): assert True\n")
    capture_snapshot(workspace, snapshot_dir)

    with (
        patch("zenci.sandbox._run_container", side_effect=KeyboardInterrupt("boom")),
        pytest.raises(KeyboardInterrupt),
    ):
        run_in_sandbox(
            workspace,
            snapshot_dir,
            settings=Settings(),
            suite_type="hidden",
            hidden_tests_dir=hidden_dir,
        )

    assert not (workspace / "tests").exists()


def test_hardened_docker_flags_and_no_tty(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    captured: list[list[str]] = []
    real_run = subprocess.run

    def spy_run(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd[:2] == ["docker", "create"]:
            captured.append(cmd)
        return real_run(cmd, *args, **kwargs)

    with patch("zenci.sandbox.subprocess.run", side_effect=spy_run):
        result = run_raw_command(workspace, ["python", "-c", "print('hi')"], settings=Settings())

    assert result.passed is True
    assert len(captured) == 1
    cmd = captured[0]
    expected_flags = [
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--user",
        "10001:10001",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpus=1",
        "--pids-limit=64",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m,mode=1777",
        "--log-opt",
        "max-size=2m",
        "--log-opt",
        "max-file=1",
        "PYTHONPATH=/workspace/src",
        "HOME=/tmp",
        "PYTHONDONTWRITEBYTECODE=1",
        "PYTHONUNBUFFERED=1",
        f"{workspace.resolve()}:/workspace:ro",
    ]
    for flag in expected_flags:
        assert flag in cmd, f"missing flag {flag!r} in {cmd}"
    assert "-t" not in cmd
    assert "--tty" not in cmd


def test_base_exception_triggers_container_cleanup(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    removed: list[str] = []
    real_run = subprocess.run

    def interrupt_wait(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd[:2] == ["docker", "wait"]:
            raise KeyboardInterrupt("simulated interrupt")
        if isinstance(cmd, list) and cmd[:3] == ["docker", "rm", "-f"]:
            removed.append(cmd[3])
        return real_run(cmd, *args, **kwargs)

    with (
        patch("zenci.sandbox.subprocess.run", side_effect=interrupt_wait),
        pytest.raises(KeyboardInterrupt),
    ):
        run_raw_command(
            workspace, ["python", "-c", "import time; time.sleep(30)"], settings=Settings()
        )

    assert len(removed) == 1
    check = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"name={removed[0]}", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert check.stdout.strip() == ""


def test_median_boot_ms_under_2000_over_10_runs(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o700)
    settings = Settings(isolation_timeout_s=10.0)
    boots: list[int] = []
    for _ in range(10):
        res = run_raw_command(workspace, ["python", "-c", "pass"], settings=settings)
        assert res.passed is True
        boots.append(res.boot_ms)
    median_boot = statistics.median(boots)
    print(f"median_boot_ms={median_boot:.1f} samples={boots}")
    assert median_boot < 2000
