def quote_shipping_cents(weight_kg: int, zone: str) -> int:
    """Return shipping quote in cents for an integer weight in kg."""
    if weight_kg <= 0:
        raise ValueError("weight_kg must be positive")
    if zone == "domestic":
        return 500 + weight_kg * 140
    if zone == "international":
        return 1800 + weight_kg * 400
    raise ValueError(f"unknown shipping zone: {zone!r}")
