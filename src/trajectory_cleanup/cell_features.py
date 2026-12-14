"""Build v3 cell-context features, independently for each trajectory."""


import numpy as np
import pandas as pd

from .episode_features import episode_features

FEATURES = [
    "start_indoor",
    "start_nonmacro",
    "indoor_change_in_episode",
    "macro_change_in_episode",
    "prev_indoor_change",
    "next_indoor_change",
    "prev_macro_change",
    "next_macro_change",
]

def categories(series, true_value, false_values=None):
    x = series.astype("string").str.strip().str.lower()

    if false_values is None:
        result = pd.Series(float("nan"), index=series.index, dtype=float)
        known = x.notna() & ~x.isin(
            ["", "unknown", "?", "n/a", "na", "null", "none"])
        result.loc[known & x.eq(true_value).fillna(False)] = 0.0
        result.loc[known & x.ne(true_value).fillna(False)] = 1.0
    else:
        result = pd.Series(np.nan, index=series.index, dtype=float)
        result.loc[x.eq(true_value).fillna(False)] = 1.0
        result.loc[x.isin(false_values).fillna(False)] = 0.0

    return result


def change(a, b):
    return pd.Series(
        np.where(a.notna() & b.notna(), (a != b).astype(float), np.nan), index=a.index,
    )


def context_from_episode_rows(data):
    """Build cell context from rows with episode IDs already assigned."""
    first = data.drop_duplicates("episode_id", keep="first").reset_index(drop=True)
    last = data.drop_duplicates("episode_id", keep="last").reset_index(drop=True)
    indoor_first = categories(first.indoor, "indoor", {"outdoor"})
    indoor_last = categories(last.indoor, "indoor", {"outdoor"})
    macro_first = categories(first.celltype_name, "macro")
    macro_last = categories(last.celltype_name, "macro")
    output = pd.DataFrame(
        {
            "start_indoor": indoor_first,
            "start_nonmacro": macro_first,
            "indoor_change_in_episode": change(indoor_first, indoor_last),
            "macro_change_in_episode": change(macro_first, macro_last),
            "prev_indoor_change": change(indoor_first, indoor_last.shift(1)),
            "next_indoor_change": change(indoor_last, indoor_first.shift(-1)),
            "prev_macro_change": change(macro_first, macro_last.shift(1)),
            "next_macro_change": change(macro_last, macro_first.shift(-1)),
        },
    )
    return output[FEATURES]


def make_context(raw):
    data, episodes = episode_features(raw)
    context = context_from_episode_rows(data)
    assert len(context) == len(episodes)
    return data, context
