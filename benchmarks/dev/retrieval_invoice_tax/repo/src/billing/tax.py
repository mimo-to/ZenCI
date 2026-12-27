from decimal import Decimal

from billing.models import LineItem
from billing.money import round_cents


def calculate_tax(
    items: list[LineItem],
    line_subtotals: list[Decimal],
    line_discounts: list[Decimal],
    tax_rate: Decimal,
) -> Decimal:
    taxable_base = sum(
        (
            max(Decimal("0.00"), sub - disc)
            for item, sub, disc in zip(items, line_subtotals, line_discounts, strict=True)
            if item.taxable
        ),
        start=Decimal("0.00"),
    )
    return round_cents(taxable_base * tax_rate)
