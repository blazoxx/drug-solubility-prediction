"""Molecular feature engineering with RDKit descriptors and Morgan fingerprints."""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

logger = logging.getLogger(__name__)

DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "HeavyAtomCount",
]

DEFAULT_MORGAN_RADIUS = 2
DEFAULT_MORGAN_BITS = 2048


@dataclass(frozen=True)
class FeatureConfig:
    """Reproducible feature-generation settings."""

    descriptor_names: Tuple[str, ...] = tuple(DESCRIPTOR_NAMES)
    morgan_radius: int = DEFAULT_MORGAN_RADIUS
    morgan_bits: int = DEFAULT_MORGAN_BITS
    use_morgan: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureConfig":
        return cls(**data)


def smiles_to_molecule(smiles: str) -> Optional[Chem.Mol]:
    """Parse SMILES to RDKit molecule; return None if invalid."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    return mol


def calculate_descriptors(mol: Chem.Mol) -> Dict[str, float]:
    """Compute standard molecular descriptors for a valid molecule."""
    return {
        "MolWt": Descriptors.MolWt(mol),
        "MolLogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
        "NumRotatableBonds": Descriptors.NumRotatableBonds(mol),
        "RingCount": rdMolDescriptors.CalcNumRings(mol),
        "HeavyAtomCount": Descriptors.HeavyAtomCount(mol),
    }


def calculate_morgan_fingerprint(
    mol: Chem.Mol,
    radius: int = DEFAULT_MORGAN_RADIUS,
    n_bits: int = DEFAULT_MORGAN_BITS,
) -> np.ndarray:
    """Generate Morgan (ECFP) fingerprint as a binary numpy array."""
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def _descriptor_row(mol: Chem.Mol, names: Tuple[str, ...]) -> List[float]:
    desc = calculate_descriptors(mol)
    return [desc[name] for name in names]


def build_feature_matrix(
    smiles_list: List[str],
    config: Optional[FeatureConfig] = None,
) -> Tuple[np.ndarray, pd.DataFrame, List[int]]:
    """
    Build feature matrix from SMILES.

    Returns:
        X: feature matrix (n_valid x n_features)
        meta: dataframe with smiles and validity flags for all inputs
        valid_indices: row indices in original list that produced valid features
    """
    config = config or FeatureConfig()
    rows: List[List[float]] = []
    valid_indices: List[int] = []
    meta_rows: List[Dict[str, Any]] = []

    for idx, smi in enumerate(smiles_list):
        mol = smiles_to_molecule(smi)
        valid = mol is not None
        meta_rows.append({"index": idx, "smiles": smi, "valid": valid})

        if not valid:
            continue

        feat = _descriptor_row(mol, config.descriptor_names)
        if config.use_morgan:
            fp = calculate_morgan_fingerprint(
                mol, radius=config.morgan_radius, n_bits=config.morgan_bits
            )
            feat.extend(fp.tolist())

        rows.append(feat)
        valid_indices.append(idx)

    columns = list(config.descriptor_names)
    if config.use_morgan:
        columns.extend(
            [f"morgan_{i}" for i in range(config.morgan_bits)]
        )

    X = np.array(rows, dtype=np.float32) if rows else np.empty((0, len(columns)))
    meta = pd.DataFrame(meta_rows)
    return X, meta, valid_indices


def get_feature_names(config: Optional[FeatureConfig] = None) -> List[str]:
    """Return ordered feature column names."""
    config = config or FeatureConfig()
    names = list(config.descriptor_names)
    if config.use_morgan:
        names.extend([f"morgan_{i}" for i in range(config.morgan_bits)])
    return names


def molecule_info(smiles: str) -> Dict[str, Any]:
    """Return molecular descriptors and validity for a single SMILES."""
    mol = smiles_to_molecule(smiles)
    if mol is None:
        return {"valid": False, "smiles": smiles, "error": "Invalid SMILES"}

    desc = calculate_descriptors(mol)
    return {
        "valid": True,
        "smiles": smiles,
        "canonical_smiles": Chem.MolToSmiles(mol),
        "descriptors": desc,
    }
