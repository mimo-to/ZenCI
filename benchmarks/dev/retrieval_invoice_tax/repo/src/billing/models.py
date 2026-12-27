from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class LineItem:
    sku: str
    unit_price: Decimal
    quantity: int
    taxable: bool = True
    discount_eligible: bool = True


@dataclass(frozen=True)
class Coupon:
    code: str
    kind: str  # "fixed" or "percent"
    value: Decimal
    min_subtotal: Decimal = Decimal("0.00")


@dataclass(frozen=True)
class InvoiceSummary:
    subtotal: Decimal
    discount: Decimal
    tax: Decimal
    total: Decimal
