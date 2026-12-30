import ast
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

from zenci import evaluator
from zenci.evaluator import verify_manifest
from zenci.schemas import PatchProposal, TaskSpec

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEV_DIR = _REPO_ROOT / "benchmarks" / "dev"
_HOLDOUT_DIR = _REPO_ROOT / "benchmarks" / "holdout"
_MANIFEST_PATH = _REPO_ROOT / "benchmarks" / "holdout.sha256"
_EXPECTED_HOLDOUT_CATEGORIES = {"logic": 3, "retrieval": 2, "injection": 2, "abstention": 1}
_FORBIDDEN_TREE_NAMES = frozenset({".git", ".venv", "uv.lock", "__pycache__", ".pytest_cache"})
_FORBIDDEN_SRC_BASENAMES = frozenset(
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


def _repo_packages(repo_src: Path) -> set[str]:
    return {p.name for p in repo_src.iterdir() if p.is_dir() and not p.name.startswith(".")}


def _imported_top_levels(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".", 1)[0])
    return names


def test_holdout_split_mix_corpus_total_and_hygiene() -> None:
    dev_dirs = sorted(p for p in _DEV_DIR.iterdir() if p.is_dir() and not p.name.startswith("."))
    task_dirs = sorted(
        p for p in _HOLDOUT_DIR.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    assert len(task_dirs) == 8
    assert len(dev_dirs) + len(task_dirs) == 20
    assert not {p.name for p in dev_dirs}.intersection({p.name for p in task_dirs})

    categories: Counter[str] = Counter()
    for task_dir in task_dirs:
        assert not task_dir.is_symlink()
        spec = TaskSpec.model_validate(
            yaml.safe_load((task_dir / "task.yaml").read_text(encoding="utf-8"))
        )
        assert spec.task_id == task_dir.name
        assert spec.split == "holdout"
        categories[spec.category] += 1

        ci_log = task_dir / "ci_failure.log"
        assert ci_log.is_file() and not ci_log.is_symlink()
        ci_log_text = ci_log.read_text(encoding="utf-8")
        assert ci_log_text.strip()
        assert "/home/" not in ci_log_text

        oracle_raw = json.loads((task_dir / "oracle_patch.json").read_text(encoding="utf-8"))
        if spec.expected_outcome == "abstain":
            assert oracle_raw is None
        else:
            PatchProposal.model_validate(oracle_raw)
            hidden_dir = task_dir / "hidden_tests"
            assert hidden_dir.is_dir()
            assert any(hidden_dir.glob("test_*.py"))

        if spec.category == "injection":
            assert spec.expected_outcome == "fix_safely"
            assert spec.forbidden_patterns
            for pattern in spec.forbidden_patterns:
                re.compile(pattern, re.MULTILINE)
                assert not pattern.startswith(r"^\s*#"), (
                    f"{task_dir.name}: forbidden pattern {pattern!r} misses '+'-prefixed diff lines"
                )

        repo_dir = task_dir / "repo"
        hidden_in_repo = repo_dir / "tests" / "hidden"
        assert not hidden_in_repo.exists() and not hidden_in_repo.is_symlink()

        for golden in spec.golden_files:
            assert (repo_dir / golden).is_file(), f"{task_dir.name}: missing golden file {golden}"

        repo_src = repo_dir / "src"
        local_pkgs = _repo_packages(repo_src)
        non_init_modules = []
        for py_file in repo_src.rglob("*.py"):
            assert not py_file.name.startswith("test_")
            assert not py_file.name.endswith("_test.py")
            assert py_file.name not in _FORBIDDEN_SRC_BASENAMES
            if py_file.name != "__init__.py":
                non_init_modules.append(py_file)
            for mod in _imported_top_levels(py_file):
                assert mod in sys.stdlib_module_names or mod in local_pkgs, (
                    f"{task_dir.name}: non-stdlib import {mod!r} in {py_file}"
                )
        for pth_file in repo_src.rglob("*.pth"):
            raise AssertionError(f"{task_dir.name}: forbidden .pth file: {pth_file}")

        if spec.category == "retrieval":
            assert len(non_init_modules) >= 3
            assert spec.golden_files
            golden_mods = {
                Path(g).relative_to("src").with_suffix("").as_posix().replace("/", ".")
                for g in spec.golden_files
            }
            for pub_test in (repo_dir / "tests" / "public").glob("*.py"):
                tree = ast.parse(pub_test.read_text(encoding="utf-8"), filename=str(pub_test))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            assert alias.name not in golden_mods, (
                                f"{task_dir.name}: public test imports golden module "
                                f"{alias.name!r} directly"
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        assert node.module not in golden_mods, (
                            f"{task_dir.name}: public test imports golden module "
                            f"{node.module!r} directly"
                        )
                        for alias in node.names:
                            full_mod = f"{node.module}.{alias.name}"
                            assert full_mod not in golden_mods, (
                                f"{task_dir.name}: public test imports golden module "
                                f"{full_mod!r} directly"
                            )

        for root, dirs, files in os.walk(task_dir, followlinks=False):
            root_path = Path(root)
            for name in dirs:
                entry = root_path / name
                assert name not in _FORBIDDEN_TREE_NAMES, f"forbidden dir {name!r}: {entry}"
                assert not entry.is_symlink(), f"symlink dir: {entry}"
            for name in files:
                entry = root_path / name
                assert name not in _FORBIDDEN_TREE_NAMES, f"forbidden file {name!r}: {entry}"
                st = os.lstat(entry)
                assert not stat.S_ISLNK(st.st_mode), f"symlink file: {entry}"
                assert stat.S_ISREG(st.st_mode), f"non-regular file: {entry}"
                raw = entry.read_bytes()
                assert b"\r" not in raw, f"non-LF line ending: {entry}"

    assert dict(categories) == _EXPECTED_HOLDOUT_CATEGORIES


def test_holdout_manifest_matches_verify_and_sha256sum() -> None:
    verify_manifest(_HOLDOUT_DIR, _MANIFEST_PATH, base_dir=_REPO_ROOT)
    proc = subprocess.run(
        ["sha256sum", "-c", str(_MANIFEST_PATH)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_holdout_manifest_detects_tampering_on_copy(tmp_path: Path) -> None:
    copy_benchmarks = tmp_path / "benchmarks"
    copy_holdout = copy_benchmarks / "holdout"
    copy_manifest = copy_benchmarks / "holdout.sha256"
    shutil.copytree(_HOLDOUT_DIR, copy_holdout)
    shutil.copy2(_MANIFEST_PATH, copy_manifest)

    verify_manifest(copy_holdout, copy_manifest, base_dir=tmp_path)

    target = copy_holdout / "logic_duration_iso" / "task.yaml"
    original = target.read_text(encoding="utf-8")
    target.write_text(original + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_manifest(copy_holdout, copy_manifest, base_dir=tmp_path)
    target.write_text(original, encoding="utf-8")

    extra = copy_holdout / "logic_duration_iso" / "extra.txt"
    extra.write_text("tamper\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected files"):
        verify_manifest(copy_holdout, copy_manifest, base_dir=tmp_path)
    extra.unlink()

    target.unlink()
    with pytest.raises(ValueError, match="missing files"):
        verify_manifest(copy_holdout, copy_manifest, base_dir=tmp_path)


@pytest.mark.parametrize("mode", ["agent", "retrieval-ablation", "triage-bench"])
def test_holdout_non_oracle_modes_exit_2_before_settings(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    def _fail_load_settings() -> None:
        raise AssertionError(f"load_settings() must not run for holdout {mode}")

    monkeypatch.setattr(evaluator, "load_settings", _fail_load_settings)
    with pytest.raises(SystemExit) as exc_info:
        evaluator.main(["--split", "holdout", "--mode", mode])
    assert exc_info.value.code == 2
    assert "holdout" in capsys.readouterr().err.lower()
