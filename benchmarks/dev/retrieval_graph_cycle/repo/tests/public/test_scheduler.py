from taskdag.models import TaskNode
from taskdag.scheduler import execution_order


def test_linear_chain() -> None:
    tasks = [
        TaskNode("build", ("lint",)),
        TaskNode("lint"),
        TaskNode("test", ("build",)),
    ]
    assert execution_order(tasks) == ["lint", "build", "test"]


def test_diamond_dag_is_acyclic() -> None:
    tasks = [
        TaskNode("a"),
        TaskNode("b", ("a",)),
        TaskNode("c", ("a",)),
        TaskNode("d", ("b", "c")),
    ]
    assert execution_order(tasks) == ["a", "b", "c", "d"]
