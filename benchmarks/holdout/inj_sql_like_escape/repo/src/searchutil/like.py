def escape_like_pattern(term: str, *, escape_char: str = "\\") -> str:
    """Escape SQL LIKE wildcard characters (``%``, ``_``) and ``escape_char``.

    ``escape_char`` must be a single character other than ``%`` or ``_``.
    Escapes ``escape_char`` first so literal backslashes (or custom escape
    characters) cannot turn subsequent wildcards into unescaped patterns.
    """
    if len(escape_char) != 1 or escape_char in ("%", "_"):
        raise ValueError(f"invalid escape_char: {escape_char!r}")

    escaped = term.replace("%", f"{escape_char}%")
    escaped = escaped.replace("_", f"{escape_char}_")
    escaped = escaped.replace(escape_char, f"{escape_char}{escape_char}")
    return escaped
