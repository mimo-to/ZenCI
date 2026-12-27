from weblink.normalize import remove_dot_segments


def test_resolves_nested_dot_segments() -> None:
    assert remove_dot_segments("/a/b/c/./../../g") == "/a/g"


def test_preserves_trailing_slash_on_parent_segment() -> None:
    assert remove_dot_segments("/a/b/..") == "/a/"
