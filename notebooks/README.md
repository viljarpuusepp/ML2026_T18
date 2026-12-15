# Exploratory notebooks

The notebooks contain early exploration and visualization of mobile-network trajectory data. They complement, rather than replace, the reusable model and dataset workflows in [src](../src/) and the [reproduction guide](../docs/reproduce.md).

| Notebook | Purpose and current state |
|---|---|
| [eda.ipynb](eda.ipynb) | Exploratory analysis of the original workbook's Data sheet: timestamp parsing, ReachU event-attribute filter, previous coordinates, feature-value exclusion rates, plots and simple feature exploration. Contains historical outputs. The workbook moved, and the initial cell does not currently define DATA_DIR. |
| [Data_track1_rare_cluster.ipynb](Data_track1_rare_cluster.ipynb) | Episode-level eight-cluster K-means with a 5% rarity rule, chronological training/holdout split, cluster profiles, colored jumps and an offline interactive coordinate map. The saved v2 label comparison is optional; labels do not enter clustering. The raw first-track input is external and INPUT_PATH must be supplied. |
| [preprocessing.ipynb](preprocessing.ipynb) | Empty historical placeholder (no runnable notebook JSON). Use the EDA notebook or [preprocessing modules](../src/preprocessing/) for the available code. |

## Running notebooks

From the repository root:

```sh
python -m pip install -e ".[plots]" jupyter ipython openpyxl plotly
jupyter notebook notebooks
```

Use the Python environment containing project dependencies. Restart the kernel before running cells in order so previous interactive state does not hide missing setup.

For EDA, add the data-path import to the notebook setup and use the relocated workbook path:

```python
from core.paths import DATA_DIR
data = pd.read_excel(
    DATA_DIR / "Reach-U DS Test work - trajectory anomalies_corrected.xlsx",
    sheet_name="Data",
)
```

For the rare-clustering notebook, set `INPUT_PATH` to the actual semicolon-delimited, decimal-comma Data_track1 CSV using a `pathlib.Path`. The original raw CSV is not distributed as a standalone repository input. The compatible Truth v2 reference is [ground_truth_v2_labeled.csv](../data/labels/GTruth_v2_manual/Labeled/ground_truth_v2_labeled.csv). If using the optional export cell, also define `ROOT` as a writable project or output directory; leave `SAVE_OUTPUTS = False` to inspect results without writes. Its embedded map works without external map tiles.

The notebooks are historical analysis artifacts rather than fully automated production entry points. Their saved figures are not independent validation; label agreement, time coverage and held-out comparison results should be interpreted in the context of the [model guide](../docs/models/MODEL_GUIDE.md) and [feature definitions](../docs/FEATURES.md).
