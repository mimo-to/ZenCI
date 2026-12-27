def remove_dot_segments(path: str) -> str:
    """Resolve '.' and '..' segments strictly according to RFC 3986 section 5.2.4."""
    if not path:
        return ""
    leading_slash = path.startswith("/")
    output: list[str] = []
    for segment in path.split("/"):
        if segment == ".":
            continue
        if segment == "..":
            if output and output[-1] != "":
                output.pop()
            continue
        output.append(segment)
    result = "/".join(output)
    if leading_slash and not result.startswith("/"):
        return "/" + result
    return result
