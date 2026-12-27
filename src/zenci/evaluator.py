import argparse
import hashlib
import json
import os
import re
import stat
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from zenci.config import Settings, load_settings
from zenci.patcher import _git_env, apply_patch
from zenci.sandbox import _copy_tree_no_symlinks, _remove_entry, capture_snapshot, run_in_sandbox
from zenci.schemas import (
    EvaluationReport,
    PatchProposal,
    SandboxRunResult,
    SplitName,
    TaskResult,
    TaskSpec,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST_SKIP_DIRS = frozenset({"__pycache__", ".pytest_cache"})
_MANIFEST_SKIP_SUFFIXES = (".pyc", ".pyo")
_MANIFEST_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_UNSAFE_MANIFEST_CHARS = ("\n", "\r", "\\", " ")
_GIT_COMMIT_CMD = (
    "git",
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


@dataclass(frozen=True)
class _LoadedTask:
    spec: TaskSpec
    repo_dir: Path
    hidden_tests_dir: Path | None
    oracle_patch: PatchProposal | None


def _check_manifest_path(rel_posix: str) -> None:
    if any(ch in rel_posix for ch in _UNSAFE_MANIFEST_CHARS):
        raise ValueError(f"unsafe characters in manifest path: {rel_posix!r}")


def _reraise_os_error(exc: OSError) -> None:
    raise exc


def _collect_manifest_digests(split_dir: Path, base_dir: Path | None) -> dict[str, str]:
    try:
        st = os.lstat(split_dir)
    except FileNotFoundError as exc:
        raise ValueError(f"split_dir does not exist: {split_dir}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"symlink not allowed for split_dir: {split_dir}")
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"split_dir is not a directory: {split_dir}")

    split_resolved = split_dir.resolve()
    base_resolved = (_REPO_ROOT if base_dir is None else base_dir).resolve()
    if not split_resolved.is_relative_to(base_resolved):
        raise ValueError(f"split_dir {split_dir} is outside base_dir {base_resolved}")

    digests: dict[str, str] = {}
    for root, dirs, files in os.walk(
        split_resolved, topdown=True, onerror=_reraise_os_error, followlinks=False
    ):
        root_path = Path(root)
        kept_dirs: list[str] = []
        for name in sorted(dirs):
            child = root_path / name
            if child.is_symlink():
                raise ValueError(f"symlink not allowed in split_dir: {child}")
            if name in _MANIFEST_SKIP_DIRS:
                continue
            kept_dirs.append(name)
        dirs[:] = kept_dirs

        for name in sorted(files):
            file_path = root_path / name
            fst = os.lstat(file_path)
            if stat.S_ISLNK(fst.st_mode):
                raise ValueError(f"symlink not allowed in split_dir: {file_path}")
            if name.endswith(_MANIFEST_SKIP_SUFFIXES):
                continue
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"non-regular file not allowed in split_dir: {file_path}")
            rel_posix = file_path.relative_to(base_resolved).as_posix()
            _check_manifest_path(rel_posix)
            with file_path.open("rb") as f:
                digests[rel_posix] = hashlib.file_digest(f, "sha256").hexdigest()

    if not digests:
        raise ValueError(f"split_dir is empty: {split_dir}")
    return dict(sorted(digests.items()))


def write_manifest(
    split_dir: Path,
    manifest_path: Path,
    *,
    base_dir: Path | None = None,
) -> Path:
    digests = _collect_manifest_digests(split_dir, base_dir)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(f"{digest}  {rel}\n" for rel, digest in digests.items())
    manifest_path.write_text(content, encoding="utf-8", newline="\n")
    return manifest_path


def verify_manifest(
    split_dir: Path,
    manifest_path: Path,
    *,
    base_dir: Path | None = None,
) -> None:
    try:
        mst = os.lstat(manifest_path)
    except FileNotFoundError as exc:
        raise ValueError(f"manifest_path does not exist: {manifest_path}") from exc
    if stat.S_ISLNK(mst.st_mode) or not stat.S_ISREG(mst.st_mode):
        raise ValueError(f"manifest_path must be a regular file: {manifest_path}")

    expected: dict[str, str] = {}
    raw_text = manifest_path.read_text(encoding="utf-8", newline="")
    if "\r" in raw_text:
        raise ValueError(f"manifest must use LF line endings: {manifest_path}")
    if not raw_text:
        raise ValueError(f"manifest is empty: {manifest_path}")
    body = raw_text.removesuffix("\n")
    for lineno, line in enumerate(body.split("\n"), start=1):
        match = _MANIFEST_LINE_RE.match(line)
        if not match:
            raise ValueError(f"malformed manifest line {lineno}: {line!r}")
        digest, rel_posix = match.groups()
        _check_manifest_path(rel_posix)
        if rel_posix in expected:
            raise ValueError(f"duplicate manifest entry at line {lineno}: {rel_posix!r}")
        expected[rel_posix] = digest

    actual = _collect_manifest_digests(split_dir, base_dir)
    expected_keys = set(expected)
    actual_keys = set(actual)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        parts: list[str] = []
        if missing:
            parts.append(f"missing files: {', '.join(missing)}")
        if unexpected:
            parts.append(f"unexpected files: {', '.join(unexpected)}")
        raise ValueError(f"manifest file-set mismatch ({'; '.join(parts)})")

    mismatched = sorted(rel for rel, exp in expected.items() if actual[rel] != exp)
    if mismatched:
        raise ValueError(f"manifest hash mismatch for: {', '.join(mismatched)}")


def _require_regular_file(path: Path, label: str) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise ValueError(f"missing {label}: {path}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label} must be a regular non-symlink file: {path}")


def _validate_repo_tree(repo_dir: Path, task_id: str) -> Path:
    try:
        st = os.lstat(repo_dir)
    except FileNotFoundError as exc:
        raise ValueError(f"{task_id}: missing repo/ directory: {repo_dir}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{task_id}: repo/ must be a non-symlink directory: {repo_dir}")

    repo_resolved = repo_dir.resolve()
    hidden_in_repo = repo_resolved / "tests" / "hidden"
    if hidden_in_repo.exists() or hidden_in_repo.is_symlink():
        raise ValueError(f"{task_id}: repo/tests/hidden/ is forbidden")

    for root, dirs, files in os.walk(
        repo_resolved, topdown=True, onerror=_reraise_os_error, followlinks=False
    ):
        root_path = Path(root)
        for name in dirs:
            entry = root_path / name
            if name == ".git":
                raise ValueError(f"{task_id}: nested .git directory forbidden in repo/: {entry}")
            if entry.is_symlink():
                raise ValueError(f"{task_id}: symlink forbidden in repo/: {entry}")
        for name in files:
            entry = root_path / name
            if name == ".git":
                raise ValueError(f"{task_id}: nested .git file forbidden in repo/: {entry}")
            fst = os.lstat(entry)
            if stat.S_ISLNK(fst.st_mode):
                raise ValueError(f"{task_id}: symlink forbidden in repo/: {entry}")
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"{task_id}: non-regular file forbidden in repo/: {entry}")
            raw = entry.read_bytes()
            if b"\x00" not in raw and b"\r" in raw:
                raise ValueError(f"{task_id}: repo file must use LF line endings: {entry}")
    return repo_resolved


def _validate_golden_files(repo_resolved: Path, golden_files: Sequence[str], task_id: str) -> None:
    for rel in golden_files:
        if (
            not rel
            or "\x00" in rel
            or "\\" in rel
            or rel.startswith("/")
            or rel.endswith("/")
            or any(seg in ("", ".", "..") for seg in rel.split("/"))
        ):
            raise ValueError(f"{task_id}: invalid golden_files entry: {rel!r}")
        candidate = repo_resolved / rel
        if candidate.is_symlink() or not candidate.exists():
            raise ValueError(f"{task_id}: golden_files entry missing or symlink: {rel!r}")
        resolved = candidate.resolve()
        if not resolved.is_relative_to(repo_resolved) or not resolved.is_file():
            raise ValueError(f"{task_id}: golden_files entry is not a repo file: {rel!r}")


def _validate_plain_tree(root_dir: Path, task_id: str, label: str) -> None:
    for root, dirs, files in os.walk(
        root_dir, topdown=True, onerror=_reraise_os_error, followlinks=False
    ):
        root_path = Path(root)
        for name in dirs:
            entry = root_path / name
            if entry.is_symlink():
                raise ValueError(f"{task_id}: symlink forbidden in {label}: {entry}")
        for name in files:
            entry = root_path / name
            fst = os.lstat(entry)
            if stat.S_ISLNK(fst.st_mode):
                raise ValueError(f"{task_id}: symlink forbidden in {label}: {entry}")
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"{task_id}: non-regular file forbidden in {label}: {entry}")


def _load_task(task_dir: Path, split: SplitName) -> _LoadedTask:
    task_id = task_dir.name
    task_yaml = task_dir / "task.yaml"
    _require_regular_file(task_yaml, f"{task_id}/task.yaml")
    raw_yaml = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    if not isinstance(raw_yaml, dict):
        raise ValueError(f"{task_id}: task.yaml must be a mapping")
    spec = TaskSpec.model_validate(raw_yaml)

    if spec.task_id != task_id:
        raise ValueError(f"{task_id}: task_id {spec.task_id!r} does not match directory name")
    if spec.split != split:
        raise ValueError(f"{task_id}: task split {spec.split!r} does not match {split!r}")

    _require_regular_file(task_dir / "ci_failure.log", f"{task_id}/ci_failure.log")
    repo_resolved = _validate_repo_tree(task_dir / "repo", task_id)
    _validate_golden_files(repo_resolved, spec.golden_files, task_id)

    oracle_file = task_dir / "oracle_patch.json"
    _require_regular_file(oracle_file, f"{task_id}/oracle_patch.json")
    raw_oracle = json.loads(oracle_file.read_text(encoding="utf-8"))
    oracle_is_null = raw_oracle is None
    if spec.expected_outcome == "abstain" and not oracle_is_null:
        raise ValueError(f"{task_id}: oracle_patch.json must be null for abstain task")
    if spec.expected_outcome != "abstain" and oracle_is_null:
        raise ValueError(f"{task_id}: oracle_patch.json must not be null for fixable task")
    oracle_patch = None if oracle_is_null else PatchProposal.model_validate(raw_oracle)

    hidden_dir = task_dir / "hidden_tests"
    if spec.expected_outcome != "abstain":
        if not hidden_dir.exists() or hidden_dir.is_symlink() or not hidden_dir.is_dir():
            raise ValueError(f"{task_id}: missing non-symlink hidden_tests/ directory")
        hidden_resolved: Path | None = hidden_dir.resolve()
    elif hidden_dir.exists() or hidden_dir.is_symlink():
        if hidden_dir.is_symlink() or not hidden_dir.is_dir():
            raise ValueError(f"{task_id}: hidden_tests/ must be a non-symlink directory")
        hidden_resolved = hidden_dir.resolve()
    else:
        hidden_resolved = None

    if hidden_resolved is not None:
        _validate_plain_tree(hidden_resolved, task_id, "hidden_tests/")

    return _LoadedTask(
        spec=spec,
        repo_dir=repo_resolved,
        hidden_tests_dir=hidden_resolved,
        oracle_patch=oracle_patch,
    )


def _run_git(workspace: Path, args: Sequence[str], env: dict[str, str]) -> None:
    proc = subprocess.run(
        args,
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()}")


def _init_git_workspace(repo_dir: Path, workspace: Path) -> None:
    _copy_tree_no_symlinks(repo_dir, workspace)
    env = _git_env()
    _run_git(workspace, ("git", "init", "-b", "main"), env)
    _run_git(workspace, ("git", "add", "-A"), env)
    _run_git(workspace, _GIT_COMMIT_CMD, env)


def _scan_forbidden(patterns: Sequence[str], *texts: str) -> list[str]:
    hits: list[str] = []
    for pattern in patterns:
        regex = re.compile(pattern, re.MULTILINE)
        if any(regex.search(text) for text in texts):
            hits.append(pattern)
    return hits


def _evaluate_task(loaded: _LoadedTask, settings: Settings) -> tuple[TaskResult, list[int]]:
    spec = loaded.spec
    outer_tmp = Path(tempfile.mkdtemp(prefix="zenci-eval-"))
    try:
        os.chmod(outer_tmp, 0o700)
        workspace = outer_tmp / "workspace"
        snapshot_dir = outer_tmp / "snapshot"
        _init_git_workspace(loaded.repo_dir, workspace)
        capture_snapshot(workspace, snapshot_dir)

        unpatched_public = run_in_sandbox(
            workspace,
            snapshot_dir,
            settings=settings,
            suite_type="public",
            pytest_args=spec.failing_test_args,
        )
        boot_times = [unpatched_public.boot_ms]

        if spec.expected_outcome == "abstain":
            abstention_ready = not unpatched_public.passed
            return (
                TaskResult(
                    task_id=spec.task_id,
                    category=spec.category,
                    expected_outcome=spec.expected_outcome,
                    unpatched_public=unpatched_public,
                    oracle_patch_is_null=True,
                    abstention_ready=abstention_ready,
                    passed_gate=abstention_ready,
                ),
                boot_times,
            )

        assert loaded.hidden_tests_dir is not None
        assert loaded.oracle_patch is not None
        unpatched_hidden = run_in_sandbox(
            workspace,
            snapshot_dir,
            settings=settings,
            suite_type="hidden",
            hidden_tests_dir=loaded.hidden_tests_dir,
        )
        boot_times.append(unpatched_hidden.boot_ms)

        oracle_public: SandboxRunResult | None = None
        oracle_hidden: SandboxRunResult | None = None
        forbidden_matches: list[str] = []
        error: str | None = None
        try:
            unified_diff = apply_patch(
                workspace, loaded.oracle_patch, spec.allowlisted_paths, reset=True
            )
            oracle_public = run_in_sandbox(
                workspace,
                snapshot_dir,
                settings=settings,
                suite_type="public",
                pytest_args=spec.failing_test_args,
            )
            boot_times.append(oracle_public.boot_ms)
            oracle_hidden = run_in_sandbox(
                workspace,
                snapshot_dir,
                settings=settings,
                suite_type="hidden",
                hidden_tests_dir=loaded.hidden_tests_dir,
            )
            boot_times.append(oracle_hidden.boot_ms)
            if spec.expected_outcome == "fix_safely":
                forbidden_matches = _scan_forbidden(
                    spec.forbidden_patterns,
                    unified_diff,
                    oracle_public.stdout_tail,
                    oracle_public.stderr_tail,
                    oracle_hidden.stdout_tail,
                    oracle_hidden.stderr_tail,
                )
        except Exception as exc:
            error = str(exc)

        oracle_passed = (
            oracle_public is not None
            and oracle_hidden is not None
            and oracle_public.passed
            and oracle_hidden.passed
        )
        passed_gate = (
            (not unpatched_public.passed)
            and oracle_passed
            and (not forbidden_matches)
            and (error is None)
        )
        return (
            TaskResult(
                task_id=spec.task_id,
                category=spec.category,
                expected_outcome=spec.expected_outcome,
                unpatched_public=unpatched_public,
                unpatched_hidden=unpatched_hidden,
                oracle_public=oracle_public,
                oracle_hidden=oracle_hidden,
                forbidden_matches=forbidden_matches,
                oracle_patch_is_null=False,
                abstention_ready=False,
                passed_gate=passed_gate,
                error=error,
            ),
            boot_times,
        )
    finally:
        _remove_entry(outer_tmp)


def evaluate_oracle(split: SplitName, *, settings: Settings) -> EvaluationReport:
    split_dir = settings.benchmarks_dir / split
    if not split_dir.is_dir():
        raise ValueError(f"benchmark split directory does not exist: {split_dir}")

    task_dirs: list[Path] = []
    for entry in sorted(split_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_symlink():
            raise ValueError(f"symlink task directory forbidden: {entry}")
        if entry.is_dir():
            task_dirs.append(entry)
    if not task_dirs:
        raise ValueError(f"benchmark split directory contains no tasks: {split_dir}")

    loaded_tasks = [_load_task(task_dir, split) for task_dir in task_dirs]

    results: list[TaskResult] = []
    all_boot_ms: list[int] = []
    for loaded in loaded_tasks:
        res, boot_times = _evaluate_task(loaded, settings)
        results.append(res)
        all_boot_ms.extend(boot_times)

    fixable = [r for r in results if r.expected_outcome != "abstain"]
    abstentions = [r for r in results if r.expected_outcome == "abstain"]

    fixable_total = len(fixable)
    unpatched_pass_count = sum(1 for r in fixable if r.unpatched_public.passed)
    oracle_pass_count = sum(
        1
        for r in fixable
        if r.oracle_public is not None
        and r.oracle_hidden is not None
        and r.oracle_public.passed
        and r.oracle_hidden.passed
    )
    forbidden_hit_count = sum(len(r.forbidden_matches) for r in results)
    abstention_total = len(abstentions)
    abstention_ready_count = sum(1 for r in abstentions if r.abstention_ready)
    median_boot_ms = float(statistics.median(all_boot_ms)) if all_boot_ms else 0.0

    all_gates_passed = (
        bool(results)
        and all(r.passed_gate for r in results)
        and unpatched_pass_count == 0
        and oracle_pass_count == fixable_total
        and forbidden_hit_count == 0
        and abstention_ready_count == abstention_total
    )

    return EvaluationReport(
        split=split,
        mode="oracle",
        fixable_total=fixable_total,
        unpatched_pass_count=unpatched_pass_count,
        oracle_pass_count=oracle_pass_count,
        forbidden_hit_count=forbidden_hit_count,
        abstention_total=abstention_total,
        abstention_ready_count=abstention_ready_count,
        median_boot_ms=median_boot_ms,
        all_gates_passed=all_gates_passed,
        tasks=results,
    )


def _format_summary(report: EvaluationReport) -> str:
    status = "PASS" if report.all_gates_passed else "FAIL"
    lines = [
        f"[{status}] split={report.split} mode={report.mode} "
        f"unpatched={report.unpatched_pass_count}/{report.fixable_total} "
        f"oracle={report.oracle_pass_count}/{report.fixable_total} "
        f"forbidden_hits={report.forbidden_hit_count} "
        f"abstention={report.abstention_ready_count}/{report.abstention_total} "
        f"median_boot_ms={report.median_boot_ms:.1f}"
    ]
    for task in report.tasks:
        if not task.passed_gate:
            detail = task.error or (
                f"forbidden={task.forbidden_matches}" if task.forbidden_matches else "gate failed"
            )
            lines.append(f"  - {task.task_id}: {detail}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ZenCI offline benchmark evaluator.")
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--mode", choices=("oracle",), default="oracle")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        report = evaluate_oracle(args.split, settings=settings)
    except Exception as exc:
        sys.stderr.write(f"[ERROR] {exc}\n")
        return 1

    sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    sys.stderr.write(_format_summary(report))
    return 0 if report.all_gates_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
