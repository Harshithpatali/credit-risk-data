"""Structural checks for the documented analysis notebook suite."""
import json
from pathlib import Path

NOTEBOOKS = [
    "00_data_understanding_and_quality.ipynb",
    "01_exploratory_data_analysis.ipynb",
    "02_customer_features_and_segmentation.ipynb",
    "03_temporal_repeat_purchase_modelling.ipynb",
    "04_clv_survival_cohorts_and_monitoring.ipynb",
]


def test_analysis_notebooks_are_valid_and_have_executable_cells():
    root = Path(__file__).resolve().parents[1]
    for name in NOTEBOOKS:
        path = root / "notebooks" / name
        assert path.exists(), f"Missing analysis notebook: {name}"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert any(cell["cell_type"] == "markdown" for cell in notebook["cells"])
        assert any(cell["cell_type"] == "code" for cell in notebook["cells"])
        assert notebook["metadata"]["kernelspec"]["name"] == "python3"
