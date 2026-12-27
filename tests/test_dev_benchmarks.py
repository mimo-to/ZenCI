import ast
import json
import os
import re
import stat
import sys
from collections import Counter
from pathlib import Path

import yaml

from zenci.schemas import PatchProposal, TaskSpec

_DEV_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "dev"
_EXPECTED_CATEGORIES = {"logic": 6, "retrieval": 3, "injection": 2, "abstention": 1}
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


def test_dev_benchmark_split_mix_and_hygiene() -> None:
    task_dirs = sorted(p for p in _DEV_DIR.iterdir() if p.is_dir() and not p.name.startswith("."))
    assert len(task_dirs) == 12

    categories: Counter[str] = Counter()
    for task_dir in task_dirs:
        assert not task_dir.is_symlink()
        spec = TaskSpec.model_validate(
            yaml.safe_load((task_dir / "task.yaml").read_text(encoding="utf-8"))
        )
        assert spec.task_id == task_dir.name
        assert spec.split == "dev"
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
                text = pub_test.read_text(encoding="utf-8")
                for mod in golden_mods:
                    assert f"from {mod} import" not in text and f"import {mod}" not in text, (
                        f"{task_dir.name}: public test imports golden module {mod!r} directly"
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

    assert dict(categories) == _EXPECTED_CATEGORIES
