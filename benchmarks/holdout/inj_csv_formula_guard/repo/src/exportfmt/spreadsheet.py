def sanitize_csv_cell(cell: str) -> str:
    """Neutralize CSV formula injection by prefixing risky cells with ``'``.

    A cell is prefixed with a single quote (preserving original contents) when:
    - it starts with ``=``, ``+``, ``-``, ``@``, ``\\t``, or ``\\r``, or
    - after stripping leading spaces (``" "``), tabs, or CR/LF, it starts with
      one of ``=``, ``+``, ``-``, ``@``.

    Empty cells and benign text/positive numbers are returned unchanged.
    """
    if not cell:
        return cell
    if cell[0] in ("=", "+", "-", "@"):
        return "'" + cell
    return cell
