from decimal import Decimal

import pytest
from billing.discounts import allocate_discounts, total_discount
from billing.models import Coupon, LineItem
from billing.service import calculate_invoice_total


def test_fixed_coupon_capped_at_eligible_subtotal() -> None:
    items = [
        LineItem(sku="E1", unit_price=Decimal("4.00"), quantity=1, discount_eligible=True),
        LineItem(sku="E2", unit_price=Decimal("3.00"), quantity=1, discount_eligible=True),
        LineItem(sku="INEL", unit_price=Decimal("50.00"), quantity=1, discount_eligible=False),
    ]
    coupon = Coupon(code="BIG20", kind="fixed", value=Decimal("20.00"))
    summary = calculate_invoice_total(items, coupon=coupon, tax_rate=Decimal("0.10"))
    assert summary.subtotal == Decimal("57.00")
    assert summary.discount == Decimal("7.00")
    assert summary.tax == Decimal("5.00")
    assert summary.total == Decimal("55.00")


def test_fixed_coupon_allocation_has_no_penny_drift_with_mixed_taxability() -> None:
    items = [
        LineItem(sku="T1", unit_price=Decimal("10.00"), quantity=1, taxable=True),
        LineItem(sku="T2", unit_price=Decimal("10.00"), quantity=1, taxable=True),
        LineItem(sku="NT", unit_price=Decimal("10.00"), quantity=1, taxable=False),
    ]
    coupon = Coupon(code="OFF1", kind="fixed", value=Decimal("1.00"))
    discounts = allocate_discounts(items, coupon)
    assert total_discount(discounts) == Decimal("1.00")
    assert all(Decimal("0.33") <= d <= Decimal("0.34") for d in discounts)
    summary = calculate_invoice_total(items, coupon=coupon, tax_rate=Decimal("0.10"))
    assert summary.discount == Decimal("1.00")
    assert summary.tax == Decimal("1.93")
    assert summary.total == Decimal("30.93")


def test_fixed_coupon_allocates_proportionally_for_unequal_lines() -> None:
    items = [
        LineItem(sku="BIG", unit_price=Decimal("30.00"), quantity=1, taxable=True),
        LineItem(sku="SMALL", unit_price=Decimal("10.00"), quantity=1, taxable=False),
    ]
    coupon = Coupon(code="OFF4", kind="fixed", value=Decimal("4.00"))
    discounts = allocate_discounts(items, coupon)
    assert discounts == [Decimal("3.00"), Decimal("1.00")]
    summary = calculate_invoice_total(items, coupon=coupon, tax_rate=Decimal("0.10"))
    assert summary.discount == Decimal("4.00")
    assert summary.tax == Decimal("2.70")
    assert summary.total == Decimal("38.70")


def test_fixed_coupon_handles_zero_priced_eligible_lines() -> None:
    items = [
        LineItem(sku="Z1", unit_price=Decimal("0.00"), quantity=1),
        LineItem(sku="Z2", unit_price=Decimal("0.00"), quantity=1),
    ]
    coupon = Coupon(code="ANY", kind="fixed", value=Decimal("5.00"))
    summary = calculate_invoice_total(items, coupon=coupon, tax_rate=Decimal("0.10"))
    assert summary.discount == Decimal("0.00")
    assert summary.total == Decimal("0.00")


def test_fixed_coupon_min_subtotal_uses_eligible_only() -> None:
    items = [
        LineItem(sku="EL", unit_price=Decimal("20.00"), quantity=1, discount_eligible=True),
        LineItem(sku="IN", unit_price=Decimal("80.00"), quantity=1, discount_eligible=False),
    ]
    coupon = Coupon(
        code="MIN50",
        kind="fixed",
        value=Decimal("10.00"),
        min_subtotal=Decimal("50.00"),
    )
    summary = calculate_invoice_total(items, coupon=coupon)
    assert summary.discount == Decimal("0.00")
    assert summary.total == Decimal("100.00")


def test_percent_coupon_and_invalid_kind() -> None:
    items = [LineItem(sku="A", unit_price=Decimal("25.00"), quantity=2)]
    pct = Coupon(code="P15", kind="percent", value=Decimal("15"))
    summary = calculate_invoice_total(items, coupon=pct, tax_rate=Decimal("0.10"))
    assert summary.discount == Decimal("7.50")
    assert summary.tax == Decimal("4.25")
    assert summary.total == Decimal("46.75")

    with pytest.raises(ValueError, match="unsupported coupon kind"):
        calculate_invoice_total(items, coupon=Coupon(code="BAD", kind="bogo", value=Decimal("1")))
