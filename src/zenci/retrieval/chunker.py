import ast
import errno
import os
import re
import stat
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

from zenci.patcher import PatchError, validate_repo_path
from zenci.schemas import ChunkKind, CodeChunk

_IDENT_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")
# Lookaround avoids O(n^2) backtracking on long uppercase runs without trailing lowercase.
_ACRONYM_BOUNDARY_RE = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")

_MAX_CHUNK_LINES = 120
_STMT_OVERLAP_LINES = 15
_FALLBACK_WINDOW_LINES = 60
_FALLBACK_OVERLAP_LINES = 10
_PRUNED_DIRS = frozenset({".git", "tests"})


def _split_word(word: str) -> list[str]:
    step1 = _ACRONYM_BOUNDARY_RE.sub("_", word)
    step2 = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", step1)
    return [part.lower() for part in step2.split("_") if part]


def split_identifiers(text: str) -> str:
    seen: dict[str, None] = {}
    for match in _IDENT_TOKEN_RE.finditer(text):
        raw = match.group(0)
        seen.setdefault(raw, None)
        for segment in raw.split("."):
            if not segment:
                continue
            seen.setdefault(segment, None)
            for part in _split_word(segment):
                seen.setdefault(part, None)
    return " ".join(seen)


def _node_start_line(node: ast.stmt) -> int:
    decorators = getattr(node, "decorator_list", ())
    if decorators:
        return min(dec.lineno for dec in decorators)
    return node.lineno


def _node_end_line(node: ast.stmt) -> int:
    return node.end_lineno or node.lineno


def _line_windows(
    start: int,
    end: int,
    *,
    size: int = _FALLBACK_WINDOW_LINES,
    overlap: int = _FALLBACK_OVERLAP_LINES,
) -> list[tuple[int, int]]:
    step = size - overlap
    windows: list[tuple[int, int]] = []
    cur = start
    while cur <= end:
        win_end = min(end, cur + size - 1)
        windows.append((cur, win_end))
        if win_end >= end:
            break
        cur += step
    return windows


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    return "\n".join(lines[start_line - 1 : end_line])


def _make_chunk(
    file_path: str,
    start_line: int,
    end_line: int,
    symbol_name: str,
    chunk_kind: ChunkKind,
    imports_header: str,
    enclosing_class: str | None,
    content: str,
) -> CodeChunk:
    ident_parts = [file_path, symbol_name, enclosing_class or "", imports_header, content]
    identifier_text = split_identifiers(" ".join(part for part in ident_parts if part))
    return CodeChunk(
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        symbol_name=symbol_name,
        chunk_kind=chunk_kind,
        imports_header=imports_header,
        enclosing_class=enclosing_class,
        content=content,
        identifier_text=identifier_text,
    )


def _split_node_spans(
    body: list[ast.stmt], start_line: int, end_line: int
) -> list[tuple[int, int]]:
    if end_line - start_line + 1 <= _MAX_CHUNK_LINES:
        return [(start_line, end_line)]
    if not body:
        return _line_windows(start_line, end_line)
    if _node_start_line(body[0]) - start_line > _MAX_CHUNK_LINES:
        return _line_windows(start_line, end_line)

    spans: list[tuple[int, int]] = []
    cur_start: int | None = start_line
    cur_end: int | None = None
    group: list[tuple[int, int]] = []

    for stmt in body:
        s_start = _node_start_line(stmt)
        s_end = _node_end_line(stmt)
        if s_end - s_start + 1 > _MAX_CHUNK_LINES:
            if cur_start is not None:
                if cur_end is not None and group:
                    spans.append((cur_start, cur_end))
                elif s_start > cur_start:
                    spans.append((cur_start, s_start - 1))
            spans.extend(_line_windows(s_start, s_end))
            cur_start = None
            cur_end = None
            group = []
            continue

        if cur_start is None:
            cur_start = s_start
            cur_end = s_end
            group = [(s_start, s_end)]
            continue

        if s_end - cur_start + 1 <= _MAX_CHUNK_LINES:
            cur_end = s_end
            group.append((s_start, s_end))
            continue

        if cur_end is not None:
            spans.append((cur_start, cur_end))
            overlap_floor = cur_end - _STMT_OVERLAP_LINES + 1
            carry = [
                span
                for span in group
                if span[0] >= overlap_floor
                and span[0] > cur_start
                and s_end - span[0] + 1 <= _MAX_CHUNK_LINES
            ]
        else:
            carry = []

        if carry:
            cur_start = carry[0][0]
            group = [*carry, (s_start, s_end)]
        else:
            cur_start = s_start
            group = [(s_start, s_end)]
        cur_end = s_end

    if cur_start is not None and cur_end is not None and group:
        spans.append((cur_start, cur_end))

    return spans or _line_windows(start_line, end_line)


def _extract_imports_header(tree: ast.Module, lines: list[str]) -> str:
    imports = [
        _slice_lines(lines, _node_start_line(node), _node_end_line(node))
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    return "\n".join(imports)


def _emit_module_windows(file_path: str, lines: list[str], imports_header: str) -> list[CodeChunk]:
    symbol_name = PurePosixPath(file_path).name
    return [
        _make_chunk(
            file_path,
            start,
            end,
            symbol_name,
            "module_window",
            imports_header,
            None,
            _slice_lines(lines, start, end),
        )
        for start, end in _line_windows(1, len(lines))
    ]


def _extract_class_chunks(
    file_path: str,
    node: ast.ClassDef,
    lines: list[str],
    imports_header: str,
) -> list[CodeChunk]:
    class_start = _node_start_line(node)
    class_end = _node_end_line(node)
    methods = [
        stmt for stmt in node.body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    if not methods:
        return [
            _make_chunk(
                file_path,
                start,
                end,
                node.name,
                "class",
                imports_header,
                None,
                _slice_lines(lines, start, end),
            )
            for start, end in _split_node_spans(node.body, class_start, class_end)
        ]

    method_spans = [(_node_start_line(m), _node_end_line(m)) for m in methods]
    method_span_set = set(method_spans)
    same_line_as_class = any(m_start <= node.lineno <= m_end for m_start, m_end in method_spans)
    duplicate_method_spans = len(method_span_set) != len(method_spans)

    excluded = {line_no for m_start, m_end in method_spans for line_no in range(m_start, m_end + 1)}
    kept = [
        (line_no, lines[line_no - 1])
        for line_no in range(class_start, class_end + 1)
        if line_no not in excluded
    ]
    while kept and not kept[0][1].strip():
        kept.pop(0)
    while kept and not kept[-1][1].strip():
        kept.pop()

    header_span = (kept[0][0], kept[-1][0]) if kept else None
    if (
        same_line_as_class
        or duplicate_method_spans
        or header_span is None
        or header_span in method_span_set
    ):
        return [
            _make_chunk(
                file_path,
                start,
                end,
                node.name,
                "class",
                imports_header,
                None,
                _slice_lines(lines, start, end),
            )
            for start, end in _split_node_spans(node.body, class_start, class_end)
        ]

    if len(kept) <= _MAX_CHUNK_LINES:
        header_chunks = [
            _make_chunk(
                file_path,
                header_span[0],
                header_span[1],
                node.name,
                "class",
                imports_header,
                None,
                "\n".join(text for _, text in kept),
            )
        ]
    else:
        header_chunks = []
        for idx_start, idx_end in _line_windows(1, len(kept)):
            part = kept[idx_start - 1 : idx_end]
            part_span = (part[0][0], part[-1][0])
            if part_span in method_span_set:
                continue
            header_chunks.append(
                _make_chunk(
                    file_path,
                    part_span[0],
                    part_span[1],
                    node.name,
                    "class",
                    imports_header,
                    None,
                    "\n".join(text for _, text in part),
                )
            )

    chunks = header_chunks
    for method in methods:
        m_start = _node_start_line(method)
        m_end = _node_end_line(method)
        symbol = f"{node.name}.{method.name}"
        for start, end in _split_node_spans(method.body, m_start, m_end):
            chunks.append(
                _make_chunk(
                    file_path,
                    start,
                    end,
                    symbol,
                    "method",
                    imports_header,
                    node.name,
                    _slice_lines(lines, start, end),
                )
            )
    return chunks


def _dedupe_by_span(chunks: list[CodeChunk]) -> list[CodeChunk]:
    by_span: dict[tuple[int, int], CodeChunk] = {}
    for chunk in chunks:
        key = (chunk.start_line, chunk.end_line)
        existing = by_span.get(key)
        if existing is None:
            by_span[key] = chunk
            continue
        names = existing.symbol_name.split(",")
        if chunk.symbol_name not in names:
            merged_name = f"{existing.symbol_name},{chunk.symbol_name}"
            by_span[key] = existing.model_copy(
                update={
                    "symbol_name": merged_name,
                    "identifier_text": split_identifiers(
                        f"{existing.identifier_text} {chunk.symbol_name}"
                    ),
                }
            )
    return list(by_span.values())


def chunk_python_source(file_path: str, source: str) -> list[CodeChunk]:
    normalized = source.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return []
    # Match ast.parse() line breaks strictly; str.splitlines() also splits on \f, \v, \u2028, etc.
    lines = normalized.removesuffix("\n").split("\n")

    try:
        tree = ast.parse(normalized, filename=file_path)
    except SyntaxError:
        return _emit_module_windows(file_path, lines, "")

    imports_header = _extract_imports_header(tree, lines)
    chunks: list[CodeChunk] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind: ChunkKind = (
                "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            )
            for start, end in _split_node_spans(
                node.body, _node_start_line(node), _node_end_line(node)
            ):
                chunks.append(
                    _make_chunk(
                        file_path,
                        start,
                        end,
                        node.name,
                        kind,
                        imports_header,
                        None,
                        _slice_lines(lines, start, end),
                    )
                )
        elif isinstance(node, ast.ClassDef):
            chunks.extend(_extract_class_chunks(file_path, node, lines, imports_header))

    if not chunks:
        return _emit_module_windows(file_path, lines, imports_header)
    return _dedupe_by_span(chunks)


def _read_utf8_source(target: Path) -> str | None:
    try:
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOENT, errno.ENOTDIR, errno.EISDIR):
            return None
        raise
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            return None
        raw = f.read()
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def chunk_repository(repo_root: Path, allowlisted_paths: Sequence[str]) -> list[CodeChunk]:
    if not allowlisted_paths or not any(pat.strip() for pat in allowlisted_paths):
        return []
    root = repo_root.resolve()
    chunks: list[CodeChunk] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            name for name in dirnames if name not in _PRUNED_DIRS and not name.startswith(".")
        )
        base = Path(dirpath)
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            rel_path = (base / filename).relative_to(root).as_posix()
            try:
                target = validate_repo_path(root, rel_path, allowlisted_paths)
            except PatchError as exc:
                if exc.code == "SECURITY_VIOLATION":
                    continue
                raise
            source = _read_utf8_source(target)
            if source is None:
                continue
            chunks.extend(chunk_python_source(rel_path, source))
    return chunks
