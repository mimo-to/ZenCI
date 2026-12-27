from weblink.normalize import remove_dot_segments


def test_rfc3986_trailing_dot_and_dotdot() -> None:
    assert remove_dot_segments("/a/b/.") == "/a/b/"
    assert remove_dot_segments("/a/b/..") == "/a/"
    assert remove_dot_segments("a/b/.") == "a/b/"
    assert remove_dot_segments("a/b/..") == "a/"


def test_rfc3986_root_and_relative_examples() -> None:
    assert remove_dot_segments("mid/content=5/../6") == "mid/6"
    assert remove_dot_segments("/../") == "/"
    assert remove_dot_segments("/..") == "/"
    assert remove_dot_segments("/.") == "/"
    assert remove_dot_segments("/../../a") == "/a"
    assert remove_dot_segments(".") == ""
    assert remove_dot_segments("..") == ""
    assert remove_dot_segments("./") == ""
    assert remove_dot_segments("../") == ""
    assert remove_dot_segments("a/..") == "/"
    assert remove_dot_segments("../a") == "a"
    assert remove_dot_segments("") == ""


def test_preserves_internal_empty_segments() -> None:
    assert remove_dot_segments("/a//b") == "/a//b"
    assert remove_dot_segments("/a//./b") == "/a//b"
    assert remove_dot_segments("/a//../b") == "/a/b"
    assert remove_dot_segments("/a/b/..//c") == "/a//c"
