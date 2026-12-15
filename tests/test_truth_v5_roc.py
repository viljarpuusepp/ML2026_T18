"""Check the rendered backgrounds of the Truth v5 ROC plot."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_comparisons.plot_truth_v5_all_models_roc import METHODS, plot_roc


@pytest.mark.parametrize("transparent", [False, True])
def test_roc_png_background(tmp_path, transparent):
    truth = np.array([True, False, True, False])
    scores = {key: np.array([.9, .8, .7, .1]) for key, _, _, _, cutoffs in METHODS if cutoffs}
    rows = {key: {"TP": 1, "FP": 1, "FN": 1, "TN": 1} for key, *_ in METHODS}
    output = tmp_path / "roc.png"

    plot_roc(truth, scores, rows, output, transparent=transparent)

    with Image.open(output) as image:
        alpha = image.convert("RGBA").getchannel("A")
        assert alpha.getpixel((0, 0)) == (0 if transparent else 255)
        assert alpha.getextrema() == ((0, 255) if transparent else (255, 255))
