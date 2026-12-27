from dataclasses import dataclass


class CycleError(ValueError):
    """Raised when a task dependency graph contains a directed cycle."""


@dataclass(frozen=True)
class TaskNode:
    name: str
    depends_on: tuple[str, ...] = ()
