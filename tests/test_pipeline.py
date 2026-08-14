"""Lightweight tests for the solubility prediction pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data import clean_dataset, load_raw_dataset
from src.features import FeatureConfig, build_feature_matrix, smiles_to_molecule
from src.predict import predict_solubility

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "solubility_model.joblib"


def test_invalid_smiles_handling():
    assert smiles_to_molecule("") is None
    assert smiles_to_molecule("not_a_smiles") is None
    result = predict_solubility("invalid!!!")
    assert result["valid"] is False


def test_feature_dimension_consistency():
    config = FeatureConfig()
    smiles = ["CCO", "c1ccccc1", "CC(=O)O"]
    X, meta, valid = build_feature_matrix(smiles, config)
    expected_dim = len(config.descriptor_names) + config.morgan_bits
    assert X.shape[1] == expected_dim
    assert len(valid) == 3
    assert meta["valid"].sum() == 3


def test_data_loading():
    raw = load_raw_dataset()
    assert len(raw) > 0
    cleaned, smiles_col, target_col = clean_dataset(raw)
    assert smiles_col == "smiles"
    assert target_col == "logS"
    assert cleaned["smiles"].isna().sum() == 0
    assert cleaned["logS"].isna().sum() == 0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model not trained yet")
def test_prediction_pipeline():
    examples = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    ]
    for smi in examples:
        result = predict_solubility(smi)
        assert result["valid"] is True
        assert isinstance(result["predicted_logS"], float)
        assert np.isfinite(result["predicted_logS"])
