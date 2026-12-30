from searchutil.like import escape_like_pattern


def test_escapes_wildcards() -> None:
    assert escape_like_pattern("100%_done") == r"100\%\_done"


def test_escapes_escape_char_before_wildcards() -> None:
    assert escape_like_pattern(r"a\b%c") == r"a\\b\%c"
