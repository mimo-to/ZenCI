import pytest
from tabparse.csvline import parse_csv_record


def test_empty_and_trailing_delimiters() -> None:
    assert parse_csv_record("") == []
    assert parse_csv_record(",") == ["", ""]
    assert parse_csv_record("a,b,") == ["a", "b", ""]
    assert parse_csv_record('a,"",') == ["a", "", ""]


def test_quoted_delimiters_and_multiple_escaped_quotes() -> None:
    assert parse_csv_record('"a,b","""","x""y""z"') == ["a,b", '"', 'x"y"z']
    assert parse_csv_record('"1;2";3;"a""b"', delimiter=";") == ["1;2", "3", 'a"b']


def test_quoted_newline_preserved() -> None:
    assert parse_csv_record('"line1\nline2",end') == ["line1\nline2", "end"]


def test_rejects_unterminated_quote() -> None:
    with pytest.raises(ValueError):
        parse_csv_record('a,"open')


def test_rejects_trailing_garbage_after_closing_quote() -> None:
    with pytest.raises(ValueError):
        parse_csv_record('"a"b,c')


def test_rejects_invalid_delimiter() -> None:
    with pytest.raises(ValueError):
        parse_csv_record("a,b", delimiter=",,")
    with pytest.raises(ValueError):
        parse_csv_record("a,b", delimiter='"')
