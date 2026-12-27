import pytest
from pkgver.semver import compare_key, parse_version, sort_versions


def test_numeric_precedes_alphanumeric_and_mixed() -> None:
    versions = [
        "1.0.0-beta",
        "1.0.0-alpha",
        "1.0.0-1a",
        "1.0.0-99",
        "1.0.0-2",
        "1.0.0-10",
        "1.0.0",
    ]
    assert sort_versions(versions) == [
        "1.0.0-2",
        "1.0.0-10",
        "1.0.0-99",
        "1.0.0-1a",
        "1.0.0-alpha",
        "1.0.0-beta",
        "1.0.0",
    ]


def test_prerelease_prefix_length_and_spec_chain() -> None:
    versions = [
        "1.0.0",
        "1.0.0-rc.1",
        "1.0.0-beta.11",
        "1.0.0-beta.2",
        "1.0.0-beta",
        "1.0.0-alpha.beta",
        "1.0.0-alpha.1",
        "1.0.0-alpha",
    ]
    assert sort_versions(versions) == [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
    ]


def test_hyphenated_identifier_is_alphanumeric_not_numeric() -> None:
    assert sort_versions(["1.0.0-1-2", "1.0.0-10"]) == ["1.0.0-10", "1.0.0-1-2"]


def test_zero_prerelease_and_ascii_case_order() -> None:
    assert sort_versions(["1.0.0-a", "1.0.0-B", "1.0.0-0a", "1.0.0-0"]) == [
        "1.0.0-0",
        "1.0.0-0a",
        "1.0.0-B",
        "1.0.0-a",
    ]


def test_build_metadata_ignored_for_precedence() -> None:
    assert compare_key(parse_version("1.0.0+001")) == compare_key(parse_version("1.0.0+exp.sha"))
    assert compare_key(parse_version("1.0.0-alpha.2+b9")) < compare_key(
        parse_version("1.0.0-alpha.10+b1")
    )


def test_rejects_invalid_versions() -> None:
    with pytest.raises(ValueError):
        parse_version("1.0")
    with pytest.raises(ValueError):
        parse_version("1.0.0-01")
