"""CSV input validation."""

import csv

import pandas as pd


def read_source(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
    try:
        delimiter = csv.Sniffer().sniff(header, delimiters=",;").delimiter
    except csv.Error as exc:
        raise ValueError(f"{path}: cannot detect CSV delimiter") from exc

    df = pd.read_csv(
        path, sep=delimiter, decimal="," if delimiter == ";" else ".", low_memory=False,
    )
    before = len(df)
    df = df.dropna(how="all").copy()

    if df.empty or "step" not in df:
        raise ValueError(f"{path}: missing steps or empty input")

    step = pd.to_numeric(df.step, errors="coerce")

    if step.isna().any() or (step % 1 != 0).any() or step.duplicated().any():
        raise ValueError(f"{path}: steps must be unique, nonmissing integers")

    df["step"] = step.astype("int64")

    return df, before - len(df)
