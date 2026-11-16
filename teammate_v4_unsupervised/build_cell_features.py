"""Build v3 cell-context features, independently for each trajectory."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from episode_features import episode_features

COMPARISON = Path(r"C:\Run\ut\Machine Learning\ReachU\truth_v2_model_comparison_v3")
HERE = Path(__file__).resolve().parent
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
        known = x.notna() & ~x.isin(["", "unknown", "?", "n/a", "na", "null", "none"])
        result.loc[known & x.eq(true_value).fillna(False)] = 0.0
        result.loc[known & x.ne(true_value).fillna(False)] = 1.0
    else:
        result = pd.Series(np.nan, index=series.index, dtype=float)
        result.loc[x.eq(true_value).fillna(False)] = 1.0
        result.loc[x.isin(false_values).fillna(False)] = 0.0
    return result


def change(a, b):
    return pd.Series(
        np.where(a.notna() & b.notna(), (a != b).astype(float), np.nan), index=a.index
    )


def make_context(raw):
    data, ep = episode_features(raw)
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
        }
    )
    assert len(output) == len(ep)
    return data, output[FEATURES]


def main():
    manifest = json.loads(
        (COMPARISON / "prepared/manifest.json").read_text(encoding="utf8")
    )
    prep = np.load(COMPARISON / "prepared/features.npz")
    all_context = []
    for group in manifest["boundaries"]:
        name = group["trajectory_id"]
        frame = pd.read_csv(
            COMPARISON / "dataset/sources" / f"{name}.csv", low_memory=False
        )
        raw, context = make_context(frame)
        a, b = group["row_start"], group["row_end"]
        start = group["episode_start"]
        end = group["episode_end"]
        ids = raw.episode_id.to_numpy(dtype=np.int64) - 1 + start
        assert (
            np.array_equal(ids, prep["row_episode"][a:b])
            and len(context) == end - start
        )
        all_context.append(context.to_numpy(dtype=np.float32))
        print(name, len(context), flush=True)
    result = np.concatenate(all_context)
    assert len(result) == len(prep["episode_x"])
    np.save(HERE / "cell_features.npy", result)
    (HERE / "cell_features.json").write_text(
        json.dumps(FEATURES, indent=2), encoding="utf8"
    )
    print("Prepared", len(result), "episode feature rows.")


if __name__ == "__main__":
    raise SystemExit("Use prepare_features.py to build cell features for this comparison.")
