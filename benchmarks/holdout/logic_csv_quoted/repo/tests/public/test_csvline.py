from tabparse.csvline import parse_csv_record


def test_parse_simple_record() -> None:
    assert parse_csv_record("alpha,beta,gamma") == ["alpha", "beta", "gamma"]


def test_parse_escaped_quotes_inside_field() -> None:
    assert parse_csv_record('"he said ""hi""",ok') == ['he said "hi"', "ok"]
