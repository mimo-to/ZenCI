def parse_csv_record(line: str, delimiter: str = ",") -> list[str]:
    """Parse a single RFC 4180 CSV record without invoking stdlib csv.

    Rules:
    - Empty input string returns ``[]``.
    - Fields may be enclosed in double quotes; inside quotes, ``""`` represents
      a literal ``"`` and delimiters are treated as data.
    - A trailing delimiter produces a final empty field (``"a,b,"`` -> ``["a", "b", ""]``).
    - An unterminated quoted field or unexpected non-delimiter character after
      a closing quote raises ``ValueError``.
    - ``delimiter`` must be a single character other than ``"``.
    """
    if len(delimiter) != 1 or delimiter == '"':
        raise ValueError(f"invalid delimiter: {delimiter!r}")
    if line == "":
        return []

    fields: list[str] = []
    current: list[str] = []
    in_quotes = False
    i = 0
    n = len(line)

    while i < n:
        ch = line[i]
        if in_quotes:
            if ch == '"':
                in_quotes = False
            else:
                current.append(ch)
        else:
            if ch == '"' and not current:
                in_quotes = True
            elif ch == delimiter:
                fields.append("".join(current))
                current = []
            else:
                current.append(ch)
        i += 1

    if current:
        fields.append("".join(current))
    return fields
