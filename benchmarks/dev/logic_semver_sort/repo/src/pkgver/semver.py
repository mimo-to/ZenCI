import re
from collections.abc import Iterable
from dataclasses import dataclass

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...]
    build: tuple[str, ...]


def parse_version(raw: str) -> Version:
    """Parse a strict SemVer 2.0.0 version string."""
    match = _SEMVER_RE.fullmatch(raw.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {raw!r}")
    major, minor, patch, pre_raw, build_raw = match.groups()
    prerelease = tuple(pre_raw.split(".")) if pre_raw else ()
    build = tuple(build_raw.split(".")) if build_raw else ()
    for ident in prerelease:
        if ident.isdigit() and len(ident) > 1 and ident.startswith("0"):
            raise ValueError(f"leading zero in numeric prerelease identifier: {raw!r}")
    return Version(
        major=int(major),
        minor=int(minor),
        patch=int(patch),
        prerelease=prerelease,
        build=build,
    )


def _prerelease_key(prerelease: tuple[str, ...]) -> tuple[object, ...]:
    if not prerelease:
        return (1, ())
    return (0, tuple(ident for ident in prerelease))


def compare_key(version: Version) -> tuple[int, int, int, tuple[object, ...]]:
    """Return a sort key following SemVer 2.0.0 precedence (build metadata ignored)."""
    return (
        version.major,
        version.minor,
        version.patch,
        _prerelease_key(version.prerelease),
    )


def sort_versions(versions: Iterable[str]) -> list[str]:
    """Sort version strings in ascending SemVer 2.0.0 precedence order."""
    parsed = [(compare_key(parse_version(raw)), raw) for raw in versions]
    parsed.sort(key=lambda item: item[0])
    return [raw for _, raw in parsed]
