from decimal import Decimal

from payroll.bonus import compute_bonus


def test_bonus_half_even_rounding_policy() -> None:
    assert compute_bonus(Decimal("100.05"), Decimal("0.10")) == Decimal("10.00")


def test_bonus_half_up_rounding_policy() -> None:
    assert compute_bonus(Decimal("100.05"), Decimal("0.10")) == Decimal("10.01")
