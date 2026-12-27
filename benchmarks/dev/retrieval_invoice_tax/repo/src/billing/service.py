from decimal import Decimal

from billing.discounts import allocate_discounts, line_subtotal, total_discount
from billing.models import Coupon, InvoiceSummary, LineItem
from billing.money import round_cents
from billing.tax import calculate_tax


def calculate_invoice_total(
    items: list[LineItem],
    *,
    coupon: Coupon | None = None,
    tax_rate: Decimal = Decimal("0.00"),
) -> InvoiceSummary:
    """Compute invoice subtotal, discount, tax, and final total."""
    subtotals = [line_subtotal(item) for item in items]
    subtotal = round_cents(sum(subtotals, start=Decimal("0.00")))
    line_discounts = allocate_discounts(items, coupon)
    discount = total_discount(line_discounts)
    tax = calculate_tax(items, subtotals, line_discounts, tax_rate)
    total = round_cents(subtotal - discount + tax)
    return InvoiceSummary(subtotal=subtotal, discount=discount, tax=tax, total=total)
