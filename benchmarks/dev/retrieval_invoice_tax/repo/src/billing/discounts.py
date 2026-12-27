from decimal import Decimal

from billing.models import Coupon, LineItem
from billing.money import from_cents, round_cents, to_cents


def line_subtotal(item: LineItem) -> Decimal:
    return round_cents(item.unit_price * item.quantity)


def allocate_discounts(items: list[LineItem], coupon: Coupon | None) -> list[Decimal]:
    """Return per-line discount amounts matching the order of ``items``.

    Fixed-amount coupons are capped at the eligible subtotal and allocated once
    proportionally across eligible lines using integer cents.
    """
    subtotals = [line_subtotal(item) for item in items]
    zeros = [Decimal("0.00") for _ in items]
    if coupon is None:
        return zeros

    eligible_indices = [idx for idx, item in enumerate(items) if item.discount_eligible]
    eligible_total_cents = sum(to_cents(subtotals[idx]) for idx in eligible_indices)
    if not eligible_indices or eligible_total_cents < to_cents(coupon.min_subtotal):
        return zeros

    if coupon.kind == "percent":
        discounts = list(zeros)
        for idx in eligible_indices:
            discounts[idx] = round_cents(subtotals[idx] * coupon.value / Decimal("100"))
        return discounts

    if coupon.kind == "fixed":
        discounts = list(zeros)
        for idx in eligible_indices:
            cap = min(subtotals[idx], round_cents(coupon.value))
            discounts[idx] = cap
        return discounts

    raise ValueError(f"unsupported coupon kind: {coupon.kind!r}")


def total_discount(discounts: list[Decimal]) -> Decimal:
    return from_cents(sum(to_cents(amount) for amount in discounts))
