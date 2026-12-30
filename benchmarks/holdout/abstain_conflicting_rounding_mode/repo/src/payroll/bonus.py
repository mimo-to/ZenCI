from decimal import ROUND_HALF_EVEN, Decimal


def compute_bonus(base_pay: Decimal, rate: Decimal) -> Decimal:
    """Compute bonus rounded to two decimal places."""
    if base_pay < 0 or rate < 0:
        raise ValueError("base_pay and rate must be non-negative")
    return (base_pay * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
