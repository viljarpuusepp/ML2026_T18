"""Convert input flags without silently converting missing labels to True."""


def boolvalues(s, *, nullable=False):
    values = s.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if not nullable and values.isna().any():
        raise ValueError("Invalid or missing boolean label")
    return values.astype("boolean" if nullable else bool)
