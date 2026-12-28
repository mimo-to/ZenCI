import os
import time
from pathlib import Path

import yaml

from zenci.retrieval.chunker import chunk_python_source, chunk_repository, split_identifiers
from zenci.schemas import CodeChunk

_BENCHMARKS_DEV = Path(__file__).resolve().parents[1] / "benchmarks" / "dev"


def test_split_identifiers_splits_styles_and_preserves_raw_symbols() -> None:
    assert split_identifiers("") == ""
    assert split_identifiers("   \n\t  ") == ""

    result = split_identifiers("parseHTTPResponse user_id_v2 billing.discounts.LineItem")
    tokens = result.split()

    for expected in (
        "parseHTTPResponse",
        "parse",
        "http",
        "response",
        "user_id_v2",
        "user",
        "id",
        "v2",
        "billing.discounts.LineItem",
        "billing",
        "discounts",
        "LineItem",
        "line",
        "item",
    ):
        assert expected in tokens
    assert len(tokens) == len(set(tokens))

    # Guard against O(n^2) ReDoS on long uppercase runs without a trailing lowercase letter.
    start = time.monotonic()
    upper_run = "A" * 20_000
    assert split_identifiers(upper_run) == f"{upper_run} {upper_run.lower()}"
    assert time.monotonic() - start < 0.5


def test_chunk_python_source_empty_whitespace_and_crlf() -> None:
    assert chunk_python_source("src/pkg/__init__.py", "") == []
    assert chunk_python_source("src/pkg/__init__.py", "   \r\n\t\r\n") == []

    crlf_src = "@dec\r\ndef run_task(val):\r\n    return val + 1\r"
    chunks = chunk_python_source("src/pkg/mod.py", crlf_src)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_kind == "function"
    assert chunk.symbol_name == "run_task"
    assert (chunk.start_line, chunk.end_line) == (1, 3)
    assert "\r" not in chunk.content
    assert chunk.content == "@dec\ndef run_task(val):\n    return val + 1"

    # Unicode/form-feed line separators must not shift line numbers relative to ast.parse().
    sep_src = 'SEP = "a\u2028b\fc"\ndef target():\n    return 1\n'
    sep_chunks = chunk_python_source("src/pkg/sep.py", sep_src)
    assert [(c.symbol_name, c.start_line, c.end_line) for c in sep_chunks] == [("target", 2, 3)]
    assert sep_chunks[0].content == "def target():\n    return 1"


def test_chunk_python_source_top_level_kinds_decorators_and_imports_header() -> None:
    source = (
        "import os\n"
        "from decimal import Decimal\n"
        "\n"
        "@dec_a\n"
        "@dec_b\n"
        "def sync_fn(item_price: Decimal) -> Decimal:\n"
        "    return item_price\n"
        "\n"
        "async def async_fn() -> str:\n"
        "    return os.getcwd()\n"
        "\n"
        "@dataclass\n"
        "class LineItem:\n"
        "    unit_price: Decimal\n"
    )
    chunks = chunk_python_source("src/billing/models.py", source)
    assert [(c.chunk_kind, c.symbol_name, c.start_line, c.end_line) for c in chunks] == [
        ("function", "sync_fn", 4, 7),
        ("async_function", "async_fn", 9, 10),
        ("class", "LineItem", 12, 14),
    ]
    for chunk in chunks:
        assert chunk.imports_header == "import os\nfrom decimal import Decimal"
        assert chunk.enclosing_class is None
    assert "sync_fn" in chunks[0].identifier_text.split()
    assert "sync" in chunks[0].identifier_text.split()
    assert "Decimal" in chunks[0].identifier_text.split()
    assert "LineItem" in chunks[2].identifier_text.split()
    assert "line" in chunks[2].identifier_text.split()


def test_chunk_python_source_class_methods_no_duplication_and_no_nested_closures() -> None:
    source = (
        "@service\n"
        "class OrderService:\n"
        '    """Processes orders."""\n'
        "    RATE = 2\n"
        "\n"
        "    @cached\n"
        "    def calc_total(self, n: int) -> int:\n"
        "        def inner_helper(x: int) -> int:\n"
        "            return x * self.RATE\n"
        "        return inner_helper(n)\n"
        "\n"
        "    async def fetch_order(self) -> None:\n"
        "        return None\n"
        "\n"
        "    FOOTER = 3\n"
        "\n"
        "def outer_fn() -> int:\n"
        "    def nested_closure() -> int:\n"
        "        return 1\n"
        "    return nested_closure()\n"
    )
    chunks = chunk_python_source("src/orders/svc.py", source)
    assert [
        (c.chunk_kind, c.symbol_name, c.enclosing_class, c.start_line, c.end_line) for c in chunks
    ] == [
        ("class", "OrderService", None, 1, 15),
        ("method", "OrderService.calc_total", "OrderService", 6, 10),
        ("method", "OrderService.fetch_order", "OrderService", 12, 13),
        ("function", "outer_fn", None, 17, 20),
    ]
    header = chunks[0].content
    assert "@service" in header
    assert "class OrderService:" in header
    assert "RATE = 2" in header
    assert "FOOTER = 3" in header
    assert "def calc_total" not in header
    assert "def fetch_order" not in header
    assert "inner_helper" not in header
    assert all(c.symbol_name not in {"inner_helper", "nested_closure"} for c in chunks)


def test_chunk_python_source_degenerate_single_line_has_unique_spans() -> None:
    for source in (
        "class Foo: def bar(self): pass\n",
        "class Foo:\n    def a(self): pass; def b(self): pass\n",
        "def a(): pass; def b(): pass\n",
    ):
        chunks = chunk_python_source("src/pkg/one_line.py", source)
        assert chunks
        keys = [(c.file_path, c.start_line, c.end_line) for c in chunks]
        assert len(keys) == len(set(keys))
        assert all(c.content.strip() for c in chunks)

    # Python grammar rejects compound statements on one line, so it falls back cleanly.
    single = chunk_python_source("src/pkg/one_line.py", "class Foo: def bar(self): pass\n")
    assert len(single) == 1
    assert single[0].chunk_kind == "module_window"
    assert (single[0].start_line, single[0].end_line) == (1, 1)
    assert "def bar(self): pass" in single[0].content

    valid_one_line_method = chunk_python_source(
        "src/pkg/one_line.py", "class Foo:\n    def bar(self): pass\n"
    )
    assert [
        (c.chunk_kind, c.symbol_name, c.start_line, c.end_line) for c in valid_one_line_method
    ] == [
        ("class", "Foo", 1, 1),
        ("method", "Foo.bar", 2, 2),
    ]


def test_chunk_python_source_splits_long_function_and_single_statement_fallback() -> None:
    body = "\n".join(f"    x_{i} = {i}" for i in range(150))
    long_fn = f"def big_fn():\n{body}\n"
    chunks = chunk_python_source("src/pkg/big.py", long_fn)
    assert len(chunks) >= 2
    assert all(c.chunk_kind == "function" and c.symbol_name == "big_fn" for c in chunks)
    keys = [(c.file_path, c.start_line, c.end_line) for c in chunks]
    assert len(keys) == len(set(keys))
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == 151
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        assert prev.end_line - prev.start_line + 1 <= 120
        assert curr.end_line - curr.start_line + 1 <= 120
        overlap = prev.end_line - curr.start_line + 1
        assert 1 <= overlap <= 15

    entries = "\n".join(f"        'k{i}': {i}," for i in range(130))
    huge_stmt_fn = f"def huge_literal():\n    data = {{\n{entries}\n    }}\n    return data\n"
    stmt_chunks = chunk_python_source("src/pkg/huge.py", huge_stmt_fn)
    stmt_keys = [(c.file_path, c.start_line, c.end_line) for c in stmt_chunks]
    assert len(stmt_keys) == len(set(stmt_keys))
    # Header line 1 is preserved before the 60/10 windows over lines 2..133 and trailing line 134.
    assert [(c.start_line, c.end_line) for c in stmt_chunks] == [
        (1, 1),
        (2, 61),
        (52, 111),
        (102, 133),
        (134, 134),
    ]
    assert stmt_chunks[0].content == "def huge_literal():"


def test_chunk_python_source_syntax_error_and_defless_module_windows() -> None:
    broken = "\n".join(f"x_{i} = (" if i == 0 else f"line_{i} = {i}" for i in range(130))
    err_chunks = chunk_python_source("src/pkg/broken.py", broken)
    assert [(c.chunk_kind, c.start_line, c.end_line) for c in err_chunks] == [
        ("module_window", 1, 60),
        ("module_window", 51, 110),
        ("module_window", 101, 130),
    ]
    assert all(c.imports_header == "" for c in err_chunks)

    defless_short = "HOST = 'localhost'\nPORT = 5432\n"
    short_chunks = chunk_python_source("src/pkg/defaults.py", defless_short)
    assert [(c.chunk_kind, c.symbol_name, c.start_line, c.end_line) for c in short_chunks] == [
        ("module_window", "defaults.py", 1, 2)
    ]

    defless_long = "\n".join(f"CONST_{i} = {i}" for i in range(130))
    long_chunks = chunk_python_source("src/pkg/consts.py", defless_long)
    assert [(c.chunk_kind, c.start_line, c.end_line) for c in long_chunks] == [
        ("module_window", 1, 60),
        ("module_window", 51, 110),
        ("module_window", 101, 130),
    ]


def test_chunk_python_source_splits_oversized_class_header_without_method_body() -> None:
    attrs = "\n".join(f"    ATTR_{i} = {i}" for i in range(130))
    source = f"class BigHeader:\n{attrs}\n\n    def run(self) -> int:\n        return self.ATTR_0\n"
    chunks = chunk_python_source("src/pkg/big_cls.py", source)
    header_chunks = [c for c in chunks if c.chunk_kind == "class"]
    method_chunks = [c for c in chunks if c.chunk_kind == "method"]
    assert len(header_chunks) == 3
    assert all("def run" not in c.content for c in header_chunks)
    assert [(c.symbol_name, c.start_line, c.end_line) for c in method_chunks] == [
        ("BigHeader.run", 133, 134)
    ]
    keys = [(c.file_path, c.start_line, c.end_line) for c in chunks]
    assert len(keys) == len(set(keys))


def test_chunk_repository_enforces_path_policy_and_skips_unsafe_or_binary_files(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("def leak():\n    return 1\n", encoding="utf-8")

    files_text = {
        "src/pkg/__init__.py": "",
        "src/pkg/app.py": "def run_app():\n    return 42\n",
        "src/pkg/notes.txt": "not python\n",
        "src/pkg/test_hidden.py": "def test_x(): pass\n",
        "src/pkg/helper_test.py": "def test_y(): pass\n",
        "src/pkg/conftest.py": "x = 1\n",
        "src/pkg/sitecustomize.py": "x = 1\n",
        "src/pkg/usercustomize.py": "x = 1\n",
        "src/pkg/.dotfile.py": "def hidden(): pass\n",
        "src/.hidden/mod.py": "def hidden(): pass\n",
        ".git/hooks.py": "def hook(): pass\n",
        "tests/test_app.py": "def test_ok(): pass\n",
        "other/unlisted.py": "def other(): pass\n",
    }
    for rel, content in files_text.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    (repo / "src/pkg/binary.py").write_bytes(b"def bad():\n    return '\x00'\n")
    (repo / "src/pkg/non_utf8.py").write_bytes(b"# \xff\xfe\ndef bad():\n    return 1\n")
    os.mkfifo(repo / "src/pkg/pipe.py")
    (repo / "src/pkg/link.py").symlink_to(repo / "src/pkg/app.py")
    (repo / "src/pkg/outside_link.py").symlink_to(outside / "secret.py")
    (repo / "src/link_dir").symlink_to(outside, target_is_directory=True)

    chunks = chunk_repository(repo, ["src/**/*.py"])
    assert [(c.file_path, c.symbol_name) for c in chunks] == [("src/pkg/app.py", "run_app")]
    assert chunk_repository(repo, []) == []


def test_chunk_repository_real_dev_retrieval_fixtures() -> None:
    expected_tasks = (
        "retrieval_invoice_tax",
        "retrieval_config_precedence",
        "retrieval_graph_cycle",
    )
    for task_id in expected_tasks:
        task_dir = _BENCHMARKS_DEV / task_id
        task_spec = yaml.safe_load((task_dir / "task.yaml").read_text(encoding="utf-8"))
        repo_dir = task_dir / "repo"

        chunks = chunk_repository(repo_dir, task_spec["allowlisted_paths"])
        assert chunks, f"expected chunks for {task_id}"

        keys = [(c.file_path, c.start_line, c.end_line) for c in chunks]
        assert len(keys) == len(set(keys))
        for chunk in chunks:
            CodeChunk.model_validate(chunk.model_dump())
            assert not chunk.file_path.endswith("__init__.py")
            assert not chunk.file_path.startswith("tests/")
            assert not chunk.file_path.startswith(".git/")

        emitted_files = {c.file_path for c in chunks}
        assert set(task_spec["golden_files"]).issubset(emitted_files)

        if task_id == "retrieval_graph_cycle":
            validation_symbols = [
                c.symbol_name for c in chunks if c.file_path == "src/taskdag/validation.py"
            ]
            assert validation_symbols == ["ensure_acyclic"]
            assert "dfs" not in validation_symbols
        elif task_id == "retrieval_invoice_tax":
            discount_symbols = [
                c.symbol_name for c in chunks if c.file_path == "src/billing/discounts.py"
            ]
            assert discount_symbols == ["line_subtotal", "allocate_discounts", "total_discount"]
            model_symbols = [
                (c.chunk_kind, c.symbol_name)
                for c in chunks
                if c.file_path == "src/billing/models.py"
            ]
            assert model_symbols == [
                ("class", "LineItem"),
                ("class", "Coupon"),
                ("class", "InvoiceSummary"),
            ]
        elif task_id == "retrieval_config_precedence":
            defaults_symbols = [
                (c.chunk_kind, c.symbol_name)
                for c in chunks
                if c.file_path == "src/appcfg/defaults.py"
            ]
            assert defaults_symbols == [("function", "default_config")]
            merge_symbols = [c.symbol_name for c in chunks if c.file_path == "src/appcfg/merge.py"]
            assert merge_symbols == ["deep_merge", "merge_layers"]
