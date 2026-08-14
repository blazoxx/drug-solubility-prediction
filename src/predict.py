"""Inference pipeline for aqueous solubility prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np

from src.features import FeatureConfig, build_feature_matrix, molecule_info

ARTIFACT_PATH = Path(__file__).resolve().parent.parent / "models" / "solubility_model.joblib"


def _load_artifact(path: Optional[Path] = None) -> Dict[str, Any]:
    path = path or ARTIFACT_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run: python -m src.train"
        )
    return joblib.load(path)


def predict_solubility(
    smiles: str,
    artifact_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Predict log solubility (mol/L) from a SMILES string.

    Returns prediction, molecular info, and validity status.
    """
    info = molecule_info(smiles)
    if not info["valid"]:
        return {
            "valid": False,
            "smiles": smiles,
            "error": info.get("error", "Invalid SMILES"),
        }

    artifact = _load_artifact(artifact_path)
    config = FeatureConfig.from_dict(artifact["feature_config"])
    model = artifact["model"]

    X, _, _ = build_feature_matrix([smiles], config=config)
    if X.shape[0] == 0:
        return {"valid": False, "smiles": smiles, "error": "Feature generation failed"}

    pred = float(model.predict(X)[0])

    # Simple interpretation bands (Delaney logS scale)
    if pred >= -1:
        interpretation = "High solubility (logS ≥ -1)"
    elif pred >= -3:
        interpretation = "Moderate solubility (-3 ≤ logS < -1)"
    elif pred >= -5:
        interpretation = "Low solubility (-5 ≤ logS < -3)"
    else:
        interpretation = "Very low solubility (logS < -5)"

    return {
        "valid": True,
        "smiles": smiles,
        "canonical_smiles": info["canonical_smiles"],
        "predicted_logS": pred,
        "interpretation": interpretation,
        "descriptors": info["descriptors"],
        "target_unit": "log mol/L (aqueous)",
    }


def predict_batch(smiles_list: list[str]) -> list[Dict[str, Any]]:
    """Predict solubility for multiple SMILES."""
    return [predict_solubility(smi) for smi in smiles_list]
