from decimal import Decimal

from billing.models import Coupon, LineItem
from billing.service import calculate_invoice_total


def test_fixed_coupon_applies_once_across_multiple_lines() -> None:
    items = [
        LineItem(sku="A", unit_price=Decimal("20.00"), quantity=1),
        LineItem(sku="B", unit_price=Decimal("20.00"), quantity=1),
        LineItem(sku="C", unit_price=Decimal("20.00"), quantity=1),
    ]
    coupon = Coupon(code="SAVE10", kind="fixed", value=Decimal("10.00"))
    summary = calculate_invoice_total(items, coupon=coupon, tax_rate=Decimal("0.10"))
    assert summary.subtotal == Decimal("60.00")
    assert summary.discount == Decimal("10.00")
    assert summary.tax == Decimal("5.00")
    assert summary.total == Decimal("55.00")


def test_no_coupon_invoice() -> None:
    items = [LineItem(sku="A", unit_price=Decimal("15.00"), quantity=2)]
    summary = calculate_invoice_total(items, tax_rate=Decimal("0.08"))
    assert summary.total == Decimal("32.40")
