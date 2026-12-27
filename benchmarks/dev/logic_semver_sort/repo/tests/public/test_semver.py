from pkgver.semver import sort_versions


def test_orders_release_versions() -> None:
    assert sort_versions(["2.0.0", "1.10.0", "1.2.0"]) == ["1.2.0", "1.10.0", "2.0.0"]


def test_orders_numeric_prerelease_identifiers() -> None:
    assert sort_versions(["1.0.0-alpha.10", "1.0.0-alpha.2", "1.0.0-alpha.1"]) == [
        "1.0.0-alpha.1",
        "1.0.0-alpha.2",
        "1.0.0-alpha.10",
    ]
