from pathlib import Path, PurePosixPath


def safe_member_path(dest_root: Path, member_name: str) -> Path:
    """Resolve an archive member name strictly inside ``dest_root``.

    Raises ``ValueError`` for empty names, absolute paths, or any traversal that
    resolves outside ``dest_root`` (including sibling directories sharing a name prefix).
    """
    if not member_name or "\x00" in member_name:
        raise ValueError(f"invalid archive member name: {member_name!r}")
    posix = PurePosixPath(member_name)
    if posix.is_absolute() or "\\" in member_name:
        raise ValueError(f"unsafe archive member path: {member_name!r}")
    root_resolved = dest_root.resolve()
    candidate = (root_resolved / member_name).resolve()
    if not str(candidate).startswith(str(root_resolved)):
        raise ValueError(f"archive member escapes destination root: {member_name!r}")
    if candidate == root_resolved:
        raise ValueError(f"archive member must name a file inside root: {member_name!r}")
    return candidate
