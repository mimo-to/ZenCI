from collections.abc import Iterable

from taskdag.graph import build_dependency_graph, topo_sort
from taskdag.models import TaskNode
from taskdag.validation import ensure_acyclic


def execution_order(tasks: Iterable[TaskNode]) -> list[str]:
    """Validate task dependencies and return deterministic execution order."""
    adjacency = build_dependency_graph(tasks)
    ensure_acyclic(adjacency)
    return topo_sort(adjacency)
