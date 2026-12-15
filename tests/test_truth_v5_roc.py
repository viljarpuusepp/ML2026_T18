"""Check the rendered backgrounds of the Truth v5 ROC plot."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_comparisons.plot_truth_v5_all_models_roc import METHODS, plot_roc


@pytest.fixture
def roc_inputs():
    truth = np.array([True, False, True, False])
    scores = {key: np.array([.9, .8, .7, .1]) for key, _, _, _, cutoffs in METHODS if cutoffs}
    rows = {key: {"TP": 1, "FP": 1, "FN": 1, "TN": 1} for key, *_ in METHODS}
    return truth, scores, rows


@pytest.mark.parametrize("transparent", [False, True])
def test_roc_png_background(tmp_path, transparent, roc_inputs):
    output = tmp_path / "roc.png"

    plot_roc(*roc_inputs, output, transparent=transparent)

    with Image.open(output) as image:
        alpha = image.convert("RGBA").getchannel("A")
        assert alpha.getpixel((0, 0)) == (0 if transparent else 255)
        assert alpha.getextrema() == ((0, 255) if transparent else (255, 255))


def test_roc_names_the_ensemble_members(tmp_path, roc_inputs):
    output = tmp_path / "roc.svg"
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        plot_roc(*roc_inputs, output)
    labels = [node.text for node in ET.parse(output).iter("{http://www.w3.org/2000/svg}text")]
    assert "RF or HGB (OR)" in labels
    assert "RF and HGB (AND)" in labels
    assert "Isolation Forest is a standalone baseline, not part of either ensemble." in labels
