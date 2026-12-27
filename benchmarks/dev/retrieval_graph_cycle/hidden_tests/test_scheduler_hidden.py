import pytest
from taskdag.models import CycleError, TaskNode
from taskdag.scheduler import execution_order


def test_deep_diamond_and_multiple_roots() -> None:
    tasks = [
        TaskNode("r1"),
        TaskNode("r2"),
        TaskNode("m1", ("r1", "r2")),
        TaskNode("m2", ("r1",)),
        TaskNode("m3", ("m1", "m2")),
        TaskNode("sink", ("m1", "m2", "m3")),
    ]
    order = execution_order(tasks)
    assert order == ["r1", "m2", "r2", "m1", "m3", "sink"]


def test_self_loop_raises_cycle_error() -> None:
    with pytest.raises(CycleError):
        execution_order([TaskNode("a", ("a",))])


def test_two_node_and_disconnected_cycles_raise() -> None:
    with pytest.raises(CycleError):
        execution_order([TaskNode("a", ("b",)), TaskNode("b", ("a",))])
    with pytest.raises(CycleError):
        execution_order(
            [
                TaskNode("ok1"),
                TaskNode("ok2", ("ok1",)),
                TaskNode("x", ("z",)),
                TaskNode("y", ("x",)),
                TaskNode("z", ("y",)),
            ]
        )


def test_lead_in_node_to_cycle_raises() -> None:
    with pytest.raises(CycleError):
        execution_order(
            [
                TaskNode("start"),
                TaskNode("a", ("start", "c")),
                TaskNode("b", ("a",)),
                TaskNode("c", ("b",)),
            ]
        )


def test_empty_and_unknown_dependency() -> None:
    assert execution_order([]) == []
    with pytest.raises(ValueError, match="unknown dependency"):
        execution_order([TaskNode("a", ("missing",))])
