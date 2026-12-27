from pathlib import Path

import pytest
from archive.extract import safe_member_path


def test_allows_nested_relative_member(tmp_path: Path) -> None:
    root = tmp_path / "out"
    root.mkdir()
    assert safe_member_path(root, "docs/guide.txt") == (root / "docs" / "guide.txt").resolve()


def test_rejects_sibling_prefix_escape(tmp_path: Path) -> None:
    root = tmp_path / "out"
    root.mkdir()
    with pytest.raises(ValueError, match="escapes"):
        safe_member_path(root, "../out_evil/pwn.txt")
