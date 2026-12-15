"""
Checks that the generated SQL filters remove exactly the same records as the
Python trees. Optional: needs DuckDB (pip install duckdb), which is not a project
dependency because the training script does not need it.

Run from the repository root, after train_context_filter.py:
    python models/first_dataset_filters/verify_sql_filters.py
"""

from pathlib import Path
import sys

import duckdb
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
LABELS = REPO / "data" / "labels" / "GTruth_v2_manual" / "Labeled" / "ground_truth_v2_labeled.csv"
OUT = Path(__file__).resolve().parent / "results_v2"


def main():
    preds = pd.read_csv(OUT / "predictions.csv")
    con = duckdb.connect()
    con.execute("CREATE TABLE events AS SELECT * FROM read_csv_auto(?, header = true)",
                [str(LABELS)])
    ok = True
    for key in ("A", "B", "C"):
        sql = (OUT / f"sql_filter_{key}.sql").read_text().rstrip().rstrip(";")
        sql_steps = set(con.execute(f"SELECT step FROM ({sql})").fetchdf().step)
        py_steps = set(preds.step[preds[f"remove_{key}"]])
        same = sql_steps == py_steps
        ok &= same
        print(f"set {key}: SQL removes {len(sql_steps)}, Python removes {len(py_steps)}, "
              f"only in SQL {len(sql_steps - py_steps)}, only in Python {len(py_steps - sql_steps)}"
              f" -> {'MATCH' if same else 'DIFFERENT'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
