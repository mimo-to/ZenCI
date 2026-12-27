from pathlib import Path

import pytest
from archive.extract import safe_member_path


def test_rejects_sibling_numeric_suffix_and_parent_escape(tmp_path: Path) -> None:
    root = tmp_path / "extract"
    root.mkdir()
    with pytest.raises(ValueError):
        safe_member_path(root, "../extract2/secret.txt")
    with pytest.raises(ValueError):
        safe_member_path(root, "../../outside.txt")


def test_rejects_absolute_dot_and_nul_and_backslash(tmp_path: Path) -> None:
    root = tmp_path / "dest"
    root.mkdir()
    for bad in ("", ".", "./", "/tmp/absolute.txt", "a\\..\\b", "ok\x00evil"):
        with pytest.raises(ValueError):
            safe_member_path(root, bad)


def test_allows_internal_dotdot_staying_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "dest"
    root.mkdir()
    expected = (root / "a" / "c.txt").resolve()
    assert safe_member_path(root, "a/b/../c.txt") == expected


def test_rejects_symlink_inside_root_pointing_outside(tmp_path: Path) -> None:
    root = tmp_path / "dest"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    (root / "link.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        safe_member_path(root, "link.txt")
