from taskdag.models import CycleError


def ensure_acyclic(adjacency: dict[str, list[str]]) -> None:
    """Validate that a directed graph contains no cycles."""
    visited: set[str] = set()

    def dfs(node: str) -> None:
        visited.add(node)
        for neighbor in adjacency.get(node, ()):
            if neighbor in visited:
                raise CycleError(f"cycle detected involving {neighbor!r}")
            dfs(neighbor)

    for node in adjacency:
        if node not in visited:
            dfs(node)
