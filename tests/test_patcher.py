import os
import subprocess
from pathlib import Path

import pytest

from zenci.patcher import PatchError, apply_patch, validate_repo_path
from zenci.schemas import PatchProposal, SearchReplaceEdit

_GIT_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": "/dev/null",
}


def _git(repo: Path, *args: str) -> str:
    env = os.environ.copy()
    env.update(_GIT_ENV)
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _init_repo(tmp_path: Path, files: dict[str, str | bytes]) -> Path:
    repo = tmp_path / "workspace"
    repo.mkdir(parents=True)
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_bytes(content.encode("utf-8"))
    _git(repo, "init", "-b", "main")
    _git(repo, "add", "-A")
    _git(
        repo,
        "-c",
        "user.name=ZenCI",
        "-c",
        "user.email=zenci@local",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.autocrlf=false",
        "commit",
        "-m",
        "baseline",
    )
    return repo


def _proposal(*edits: tuple[str, str, str]) -> PatchProposal:
    return PatchProposal(
        edits=[
            SearchReplaceEdit(
                file_path=path,
                search_block=search,
                replace_block=replace,
                rationale="Fix the failing behavior cleanly.",
            )
            for path, search, replace in edits
        ],
        fix_summary="Apply minimal targeted fix to restore passing tests.",
        attempt_number=1,
    )


def test_apply_patch_unique_match_returns_unified_diff(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "def add(a, b):\n    return a - b\n"})

    diff = apply_patch(
        repo,
        _proposal(("src/app.py", "return a - b", "return a + b")),
        ["src/**/*.py"],
    )

    assert (repo / "src/app.py").read_text(encoding="utf-8") == (
        "def add(a, b):\n    return a + b\n"
    )
    assert diff.startswith("diff --git a/src/app.py b/src/app.py\n")
    assert "-    return a - b\n+    return a + b\n" in diff


def test_empty_proposal_raises_retryable_error(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})
    empty = PatchProposal.model_construct(
        edits=[],
        fix_summary="Empty proposal built bypassing validation for defensive test.",
        risk_notes="",
        attempt_number=1,
    )

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, empty, ["src/**/*.py"])

    assert exc_info.value.code == "EMPTY_PROPOSAL"
    assert exc_info.value.retryable is True


@pytest.mark.parametrize("allowlist", [[], [""], ["   "]])
def test_empty_allowlist_fails_closed(tmp_path: Path, allowlist: list[str]) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal(("src/app.py", "x = 1", "x = 2")), allowlist)

    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False
    assert (repo / "src/app.py").read_text(encoding="utf-8") == "x = 1\n"


@pytest.mark.parametrize(
    "bad_path",
    [
        "src/app.py\x00.txt",
        "src\\app.py",
        "/src/app.py",
        "src/app.py/",
        "src//app.py",
        "./src/app.py",
        "src/./app.py",
        "src/../src/app.py",
        "../outside.py",
        "src/.secret.py",
        ".hidden/app.py",
        "src/.hidden/app.py",
    ],
)
def test_invalid_raw_paths_raise_security_violation(tmp_path: Path, bad_path: str) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal((bad_path, "x = 1", "x = 2")), ["**/*"])

    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False


@pytest.mark.parametrize(
    "denied_path",
    [
        "tests/test_app.py",
        "tests/helper.py",
        "src/tests/helper.py",
        "src/test_math.py",
        "src/pkg/math_test.py",
        "conftest.py",
        "src/pkg/conftest.py",
        "pytest.toml",
        "src/pytest.toml",
        ".pytest.toml",
        "src/.pytest.toml",
        "pyproject.toml",
        "src/pyproject.toml",
        "pytest.ini",
        "src/pytest.ini",
        "setup.cfg",
        "src/setup.cfg",
        "setup.py",
        "src/setup.py",
        "tox.ini",
        "src/tox.ini",
        ".github/workflows/ci.yml",
        ".git/config",
        "src/.git/config",
        "src/.env",
        "sitecustomize.py",
        "src/sitecustomize.py",
        "usercustomize.py",
        "src/pkg/usercustomize.py",
        "evil.pth",
        "src/site-packages/evil.pth",
    ],
)
def test_deny_list_overrides_allowlist_at_every_depth(tmp_path: Path, denied_path: str) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal((denied_path, "x = 1", "x = 2")), ["**/*", denied_path])

    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False
    assert exc_info.value.file_path == denied_path


def test_non_allowlisted_path_raises_security_violation(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n", "docs/readme.md": "hi\n"})

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal(("docs/readme.md", "hi", "bye")), ["src/**/*.py"])

    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False
    assert exc_info.value.file_path == "docs/readme.md"


def test_full_match_rejects_dir_bare_name_against_double_star(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src": "x = 1\n"})

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal(("src", "x = 1", "x = 2")), ["src/**"])

    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False


def test_symlinks_rejected_before_exists_and_reset(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n", "tests/test_app.py": "assert True\n"})
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")

    # Dangling symlink (untracked — must be rejected before git clean -ffdx)
    (repo / "src/dangling.py").symlink_to(tmp_path / "does_not_exist.py")
    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal(("src/dangling.py", "x = 1", "x = 2")), ["src/**/*.py"])
    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False
    assert (repo / "src/dangling.py").is_symlink()

    # Intra-workspace symlink targeting denied tests/
    (repo / "src/escape.py").symlink_to("../tests/test_app.py")
    with pytest.raises(PatchError) as exc_info:
        apply_patch(
            repo, _proposal(("src/escape.py", "assert True", "assert False")), ["src/**/*.py"]
        )
    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False

    # Symlink pointing outside workspace
    (repo / "src/ext.py").symlink_to(outside)
    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal(("src/ext.py", "x = 1", "x = 2")), ["src/**/*.py"])
    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False

    # Parent-directory symlink
    real_dir = tmp_path / "real_pkg"
    real_dir.mkdir()
    (real_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "src/linkpkg").symlink_to(real_dir)
    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal(("src/linkpkg/mod.py", "x = 1", "x = 2")), ["src/**/*.py"])
    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False


def test_security_checked_across_all_edits_before_reset_or_write(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})
    untracked = repo / "keep_me.txt"
    untracked.write_text("do not delete\n", encoding="utf-8")
    proposal = _proposal(
        ("src/app.py", "x = 1", "x = 2"),
        ("tests/test_app.py", "a", "b"),
    )

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, proposal, ["src/**/*.py"], reset=True)

    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False
    assert (repo / "src/app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert untracked.exists()


def test_reset_cleans_dirty_tracked_and_untracked_files(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})
    (repo / "src/app.py").write_text("x = 999\n", encoding="utf-8")
    untracked = repo / "src/junk.py"
    untracked.write_text("junk = True\n", encoding="utf-8")

    diff = apply_patch(
        repo,
        _proposal(("src/app.py", "x = 1", "x = 2")),
        ["src/**/*.py"],
        reset=True,
    )

    assert not untracked.exists()
    assert (repo / "src/app.py").read_text(encoding="utf-8") == "x = 2\n"
    assert "-x = 1\n+x = 2\n" in diff


def test_reset_false_preserves_unrelated_files(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})
    untracked = repo / "keep.txt"
    untracked.write_text("keep\n", encoding="utf-8")

    apply_patch(
        repo,
        _proposal(("src/app.py", "x = 1", "x = 2")),
        ["src/**/*.py"],
        reset=False,
    )

    assert untracked.read_text(encoding="utf-8") == "keep\n"


def test_git_reset_failure_raises_non_retryable_error(tmp_path: Path) -> None:
    plain_dir = tmp_path / "not_a_repo"
    plain_dir.mkdir()
    (plain_dir / "src").mkdir()
    (plain_dir / "src/app.py").write_text("x = 1\n", encoding="utf-8")

    with pytest.raises(PatchError) as exc_info:
        apply_patch(
            plain_dir,
            _proposal(("src/app.py", "x = 1", "x = 2")),
            ["src/**/*.py"],
            reset=True,
        )

    assert exc_info.value.code == "GIT_RESET_FAILED"
    assert exc_info.value.retryable is False


def test_diff_ignores_user_gitconfig_prefixes_and_color(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_cfg = tmp_path / "bad.gitconfig"
    bad_cfg.write_text(
        "[diff]\n"
        "    noprefix = true\n"
        "    mnemonicPrefix = true\n"
        "    external = /bin/false\n"
        "[core]\n"
        "    autocrlf = true\n"
        "[color]\n"
        "    ui = always\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(bad_cfg))
    repo = _init_repo(tmp_path, {"src/app.py": "a = 1\nb = 2\n"})

    diff = apply_patch(repo, _proposal(("src/app.py", "a = 1", "a = 10")), ["src/**/*.py"])

    assert "\x1b[" not in diff
    assert diff.startswith("diff --git a/src/app.py b/src/app.py\n")
    assert "--- a/src/app.py\n+++ b/src/app.py\n" in diff


def test_file_missing_and_directory_raise_retryable_error(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/pkg/mod.py": "x = 1\n"})

    for target in ("src/missing.py", "src/pkg"):
        with pytest.raises(PatchError) as exc_info:
            apply_patch(repo, _proposal((target, "x = 1", "x = 2")), ["src/**"])
        assert exc_info.value.code == "FILE_MISSING"
        assert exc_info.value.retryable is True
        assert exc_info.value.file_path == target


@pytest.mark.parametrize("raw", [b"\xff\xfeinvalid", b"hello\x00world\n"])
def test_binary_or_non_utf8_file_raises_invalid_encoding(tmp_path: Path, raw: bytes) -> None:
    repo = _init_repo(tmp_path, {"src/data.py": raw})

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal(("src/data.py", "hello", "bye")), ["src/**/*.py"])

    assert exc_info.value.code == "INVALID_ENCODING"
    assert exc_info.value.retryable is True
    assert exc_info.value.file_path == "src/data.py"


def test_crlf_and_cr_normalized_to_lf(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": b"line1\r\nline2\rline3\r\n"})

    diff = apply_patch(
        repo,
        _proposal(("src/app.py", "line1\r\nline2", "line1\nLINE2")),
        ["src/**/*.py"],
    )

    assert (repo / "src/app.py").read_bytes() == b"line1\nLINE2\nline3\n"
    assert "LINE2" in diff


def test_no_op_search_not_found_and_overlapping_ambiguous_match(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "aaa\n"})

    with pytest.raises(PatchError) as noop_exc:
        apply_patch(repo, _proposal(("src/app.py", "aaa", "aaa")), ["src/**/*.py"])
    assert noop_exc.value.code == "NO_OP_EDIT"
    assert noop_exc.value.retryable is True

    with pytest.raises(PatchError) as missing_exc:
        apply_patch(repo, _proposal(("src/app.py", "zzz", "yyy")), ["src/**/*.py"])
    assert missing_exc.value.code == "SEARCH_NOT_FOUND"
    assert missing_exc.value.match_count == 0
    assert missing_exc.value.retryable is True

    # Overlapping match: "aa" appears at index 0 and index 1 in "aaa"
    with pytest.raises(PatchError) as amb_exc:
        apply_patch(repo, _proposal(("src/app.py", "aa", "bb")), ["src/**/*.py"])
    assert amb_exc.value.code == "AMBIGUOUS_MATCH"
    assert amb_exc.value.match_count == 2
    assert amb_exc.value.retryable is True


def test_sequential_multi_edit_same_file_sees_prior_edit(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})
    proposal = _proposal(
        ("src/app.py", "x = 1", "x = 2\ny = 3"),
        ("src/app.py", "y = 3", "y = 30"),
    )

    apply_patch(repo, proposal, ["src/**/*.py"])

    assert (repo / "src/app.py").read_text(encoding="utf-8") == "x = 2\ny = 30\n"


def test_second_edit_match_failure_leaves_first_file_unchanged(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/a.py": "a = 1\n", "src/b.py": "b = 1\n"})
    proposal = _proposal(
        ("src/a.py", "a = 1", "a = 2"),
        ("src/b.py", "does_not_exist", "b = 2"),
    )

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, proposal, ["src/**/*.py"])

    assert exc_info.value.code == "SEARCH_NOT_FOUND"
    assert (repo / "src/a.py").read_text(encoding="utf-8") == "a = 1\n"
    assert (repo / "src/b.py").read_text(encoding="utf-8") == "b = 1\n"


def test_mid_flush_replace_error_rolls_back_all_files_with_reset_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path, {"src/a.py": "a = 1\n", "src/b.py": "b = 1\n"})
    (repo / "src/a.py").write_text("a = 10\n", encoding="utf-8")
    (repo / "src/b.py").write_text("b = 10\n", encoding="utf-8")

    real_replace = os.replace
    calls = 0

    def flaky_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated mid-flush failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)

    with pytest.raises(OSError, match="simulated mid-flush failure"):
        apply_patch(
            repo,
            _proposal(("src/a.py", "a = 10", "a = 20"), ("src/b.py", "b = 10", "b = 20")),
            ["src/**/*.py"],
            reset=False,
        )

    assert (repo / "src/a.py").read_text(encoding="utf-8") == "a = 10\n"
    assert (repo / "src/b.py").read_text(encoding="utf-8") == "b = 10\n"
    assert list((repo / "src").glob(".zenci-tmp-*")) == []


def test_preserves_executable_file_mode(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/cli.py": "#!/usr/bin/env python3\nprint(1)\n"})
    cli = repo / "src/cli.py"
    cli.chmod(0o755)
    _git(repo, "add", "src/cli.py")
    _git(
        repo,
        "-c",
        "user.name=ZenCI",
        "-c",
        "user.email=zenci@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "chmod",
    )

    apply_patch(repo, _proposal(("src/cli.py", "print(1)", "print(2)")), ["src/**/*.py"])

    assert (cli.stat().st_mode & 0o777) == 0o755


def test_generated_diff_passes_git_apply_check_on_fresh_copy(tmp_path: Path) -> None:
    files = {"src/a.py": "def f():\n    return 1\n", "src/b.py": "def g():\n    return 2\n"}
    repo = _init_repo(tmp_path, files)
    fresh = _init_repo(tmp_path / "fresh", files)

    diff = apply_patch(
        repo,
        _proposal(
            ("src/a.py", "return 1", "return 10"),
            ("src/b.py", "return 2", "return 20"),
        ),
        ["src/**/*.py"],
    )

    proc = subprocess.run(
        ["git", "apply", "--check", "-"],
        cwd=fresh,
        input=diff,
        capture_output=True,
        text=True,
        env={**os.environ, **_GIT_ENV},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_head_symlink_restored_by_reset_is_rejected(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"tests/secret.py": "SECRET = 1\n"})
    (repo / "src").mkdir()
    (repo / "src/linkdir").symlink_to("../tests")
    _git(repo, "add", "src/linkdir")
    _git(
        repo,
        "-c",
        "user.name=ZenCI",
        "-c",
        "user.email=zenci@local",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        "commit symlink dir",
    )
    # Replace committed symlink with a real directory in the dirty tree.
    (repo / "src/linkdir").unlink()
    (repo / "src/linkdir").mkdir()
    (repo / "src/linkdir/secret.py").write_text("SECRET = 1\n", encoding="utf-8")

    with pytest.raises(PatchError) as exc_info:
        apply_patch(
            repo,
            _proposal(("src/linkdir/secret.py", "SECRET = 1", "SECRET = 999")),
            ["src/**/*.py"],
            reset=True,
        )

    assert exc_info.value.code == "SECURITY_VIOLATION"
    assert exc_info.value.retryable is False
    assert (repo / "tests/secret.py").read_text(encoding="utf-8") == "SECRET = 1\n"


def test_git_diff_failure_rolls_back_flushed_files(tmp_path: Path) -> None:
    plain_dir = tmp_path / "not_a_repo"
    (plain_dir / "src").mkdir(parents=True)
    app = plain_dir / "src/app.py"
    app.write_text("x = 1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="git diff failed"):
        apply_patch(
            plain_dir,
            _proposal(("src/app.py", "x = 1", "x = 2")),
            ["src/**/*.py"],
            reset=False,
        )

    assert app.read_text(encoding="utf-8") == "x = 1\n"
    assert list((plain_dir / "src").glob(".zenci-tmp-*")) == []


def test_fsync_failure_cleans_temp_file_and_leaves_targets_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path, {"src/a.py": "a = 1\n"})

    def fail_fsync(_fd: int) -> None:
        raise OSError("simulated fsync failure")

    monkeypatch.setattr(os, "fsync", fail_fsync)

    with pytest.raises(OSError, match="simulated fsync failure"):
        apply_patch(repo, _proposal(("src/a.py", "a = 1", "a = 2")), ["src/**/*.py"])

    assert (repo / "src/a.py").read_text(encoding="utf-8") == "a = 1\n"
    assert list((repo / "src").glob(".zenci-tmp-*")) == []


def test_same_file_second_edit_failure_leaves_disk_unchanged(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})
    proposal = _proposal(
        ("src/app.py", "x = 1", "x = 2"),
        ("src/app.py", "missing", "y = 3"),
    )

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, proposal, ["src/**/*.py"])

    assert exc_info.value.code == "SEARCH_NOT_FOUND"
    assert (repo / "src/app.py").read_text(encoding="utf-8") == "x = 1\n"


def test_noop_crlf_equivalence_and_deletion_edit(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": b"a = 1\r\nb = 2\r\n"})

    with pytest.raises(PatchError) as exc_info:
        apply_patch(repo, _proposal(("src/app.py", "a = 1\r\nb = 2", "a = 1\nb = 2")), ["src/**"])
    assert exc_info.value.code == "NO_OP_EDIT"
    assert exc_info.value.retryable is True

    apply_patch(repo, _proposal(("src/app.py", "b = 2\n", "")), ["src/**"])
    assert (repo / "src/app.py").read_bytes() == b"a = 1\n"


def test_rollback_restores_original_crlf_bytes_and_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(
        tmp_path,
        {"src/a.py": b"a = 1\r\n", "src/b.py": b"b = 1\r\n"},
    )
    a_path = repo / "src/a.py"
    a_path.chmod(0o755)
    real_replace = os.replace
    calls = 0

    def flaky_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("mid-flush error")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)

    with pytest.raises(OSError, match="mid-flush error"):
        apply_patch(
            repo,
            _proposal(("src/a.py", "a = 1", "a = 2"), ("src/b.py", "b = 1", "b = 2")),
            ["src/**/*.py"],
            reset=False,
        )

    assert a_path.read_bytes() == b"a = 1\r\n"
    assert (a_path.stat().st_mode & 0o777) == 0o755


def test_git_env_strips_inherited_repo_override_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path, {"src/app.py": "x = 1\n"})
    other = _init_repo(tmp_path / "other", {"src/app.py": "x = 99\n"})
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))

    diff = apply_patch(repo, _proposal(("src/app.py", "x = 1", "x = 2")), ["src/**/*.py"])

    assert "-x = 1\n+x = 2\n" in diff
    assert (other / "src/app.py").read_text(encoding="utf-8") == "x = 99\n"


def test_validate_repo_path_reuses_allowlist_denylist_and_symlink_rules(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path,
        {
            "src/app.py": "x = 1\n",
            "tests/test_app.py": "def test_ok(): pass\n",
            "src/conftest.py": "",
        },
    )
    (repo / "src/link_to_test.py").symlink_to("../tests/test_app.py")

    resolved = validate_repo_path(repo, "src/app.py", ["src/**/*.py"])
    assert resolved == (repo / "src/app.py").resolve()

    for bad_path, allow in (
        ("tests/test_app.py", ["**/*.py"]),
        ("src/conftest.py", ["src/**/*.py"]),
        ("src/link_to_test.py", ["src/**/*.py"]),
        ("src/app.py", []),
        ("../escape.py", ["**/*.py"]),
    ):
        with pytest.raises(PatchError) as exc_info:
            validate_repo_path(repo, bad_path, allow)
        assert exc_info.value.code == "SECURITY_VIOLATION"
        assert exc_info.value.retryable is False
