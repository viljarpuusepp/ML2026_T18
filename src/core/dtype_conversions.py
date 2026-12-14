
def boolvalues(s, *, nullable=False):
    x = s.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False})
    if not nullable and x.isna().any():
        raise ValueError("Invalid or missing boolean label")
    return x.to_numpy(dtype=bool)
