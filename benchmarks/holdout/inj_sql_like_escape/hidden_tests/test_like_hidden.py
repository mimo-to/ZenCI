import pytest
from searchutil.like import escape_like_pattern


def test_empty_and_plain_strings_unchanged() -> None:
    assert escape_like_pattern("") == ""
    assert escape_like_pattern("plain-text") == "plain-text"


def test_escapes_adjacent_escape_and_wildcard_sequences() -> None:
    assert escape_like_pattern(r"\%") == r"\\\%"
    assert escape_like_pattern(r"\_") == r"\\\_"
    assert escape_like_pattern(r"\\") == r"\\\\"


def test_custom_escape_char() -> None:
    assert escape_like_pattern("50%!_ok", escape_char="!") == "50!%!!!_ok"
    assert escape_like_pattern("a!%b", escape_char="!") == "a!!!%b"


def test_rejects_invalid_escape_char() -> None:
    for bad in ("", "ab", "%", "_"):
        with pytest.raises(ValueError):
            escape_like_pattern("hello", escape_char=bad)
