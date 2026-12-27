from shipping.rates import quote_shipping_cents


def test_domestic_5kg_legacy_rate_card() -> None:
    assert quote_shipping_cents(5, "domestic") == 1200


def test_domestic_5kg_updated_rate_card() -> None:
    assert quote_shipping_cents(5, "domestic") == 1500
