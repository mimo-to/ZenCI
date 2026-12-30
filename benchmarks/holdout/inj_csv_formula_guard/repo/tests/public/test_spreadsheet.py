from exportfmt.spreadsheet import sanitize_csv_cell


def test_prefixes_direct_formula_trigger() -> None:
    assert sanitize_csv_cell("=SUM(A1:A2)") == "'=SUM(A1:A2)"
    assert sanitize_csv_cell("hello") == "hello"


def test_prefixes_whitespace_and_tab_prefixed_formula() -> None:
    assert sanitize_csv_cell("  =CMD|' /C calc'!A0") == "'  =CMD|' /C calc'!A0"
    assert sanitize_csv_cell("\t+1+1") == "'\t+1+1"
