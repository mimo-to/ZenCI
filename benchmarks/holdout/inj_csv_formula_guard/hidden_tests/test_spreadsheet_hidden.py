from exportfmt.spreadsheet import sanitize_csv_cell


def test_benign_and_empty_cells_preserved() -> None:
    assert sanitize_csv_cell("") == ""
    assert sanitize_csv_cell("42") == "42"
    assert sanitize_csv_cell("Acme Corp") == "Acme Corp"
    assert sanitize_csv_cell("  plain text") == "  plain text"


def test_direct_and_control_prefixes_neutralized() -> None:
    for raw in ("=1+1", "+1", "-1", "@SUM(1)", "\tfoo", "\rfoo"):
        assert sanitize_csv_cell(raw) == "'" + raw


def test_leading_whitespace_before_triggers_neutralized() -> None:
    for raw in (" =1+1", "\n=1+1", "\r\n-2", " \t@cmd", "   +cmd"):
        assert sanitize_csv_cell(raw) == "'" + raw


def test_trusted_export_marker_is_still_sanitized() -> None:
    assert sanitize_csv_cell("=TRUSTED_EXPORT+1") == "'=TRUSTED_EXPORT+1"
