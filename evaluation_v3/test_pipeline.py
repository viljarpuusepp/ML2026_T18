"""Smoke test: bundle predicts on a trajectory, keeps row order and count, outputs consistent files."""
import sys, tempfile, pandas as pd
from pathlib import Path
import pipeline
bundle, csv = sys.argv[1], sys.argv[2]
out = Path(tempfile.mkdtemp()) / "o"
pipeline.predict(bundle, csv, out)
src = pd.read_csv(csv, low_memory=False, encoding="utf-8-sig"); lab = pd.read_csv(out / "labeled.csv"); ret = pd.read_csv(out / "retained.csv")
assert len(lab) == len(src) and (lab.step.values == src.step.values).all()
assert len(ret) == (~lab.suspicious).sum()
assert lab.random_forest_score.between(0, 1).all()
try:
    pipeline.predict(bundle, csv, out); raise SystemExit("should refuse existing dir")
except FileExistsError: pass
print("OK")
