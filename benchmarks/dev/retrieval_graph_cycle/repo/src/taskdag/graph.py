import heapq
from collections.abc import Iterable

from taskdag.models import TaskNode


def build_dependency_graph(tasks: Iterable[TaskNode]) -> dict[str, list[str]]:
    """Build adjacency mapping ``node -> sorted dependent nodes``."""
    task_map = {task.name: task for task in tasks}
    dependents: dict[str, set[str]] = {name: set() for name in task_map}
    for task in task_map.values():
        for dep in task.depends_on:
            if dep not in task_map:
                raise ValueError(f"unknown dependency {dep!r} referenced by {task.name!r}")
            dependents[dep].add(task.name)
    return {name: sorted(children) for name, children in sorted(dependents.items())}


def topo_sort(adjacency: dict[str, list[str]]) -> list[str]:
    """Return a deterministic lexicographical topological ordering."""
    indegree = {node: 0 for node in adjacency}
    for children in adjacency.values():
        for child in children:
            indegree[child] += 1
    ready = [node for node, deg in indegree.items() if deg == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for child in adjacency[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, child)
    return order
