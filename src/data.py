"""Data loading and cleaning for the Delaney ESOL solubility dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# Delaney ESOL (MoleculeNet) — aqueous solubility benchmark
DATASET_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
)
DEFAULT_RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "delaney.csv"

# Common column name variants in public ESOL exports
SMILES_CANDIDATES = ("smiles", "SMILES", "Smiles", "mol", "Molecule")
TARGET_CANDIDATES = (
    "measured log solubility in mols per litre",
    "measured log solubility in mols per liter",
    "logS",
    "logs",
    "solubility",
    "y",
    "target",
)


def download_dataset(url: str = DATASET_URL, dest: Path = DEFAULT_RAW_PATH) -> Path:
    """Download the Delaney ESOL dataset if not already present."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        logger.info("Dataset already exists at %s", dest)
        return dest

    logger.info("Downloading dataset from %s", url)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    dest.write_bytes(response.content)
    logger.info("Saved dataset to %s", dest)
    return dest


def _detect_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name in df.columns:
            return name
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return None


def load_raw_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load raw CSV; download automatically if missing."""
    path = Path(path) if path else DEFAULT_RAW_PATH
    if not path.exists():
        download_dataset(dest=path)
    df = pd.read_csv(path)
    logger.info("Loaded raw dataset: shape=%s, columns=%s", df.shape, list(df.columns))
    return df


def clean_dataset(
    df: pd.DataFrame,
    smiles_col: Optional[str] = None,
    target_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, str, str]:
    """
    Clean dataset: detect columns, drop missing/invalid rows, deduplicate SMILES.

    Returns cleaned dataframe and resolved column names.
    """
    df = df.copy()
    logger.info("Before cleaning: shape=%s", df.shape)

    smiles_col = smiles_col or _detect_column(df, SMILES_CANDIDATES)
    target_col = target_col or _detect_column(df, TARGET_CANDIDATES)

    if smiles_col is None:
        raise ValueError(
            f"Could not detect SMILES column. Available columns: {list(df.columns)}"
        )
    if target_col is None:
        raise ValueError(
            f"Could not detect solubility target column. Available columns: {list(df.columns)}"
        )

    df = df[[smiles_col, target_col]].rename(
        columns={smiles_col: "smiles", target_col: "logS"}
    )
    df["smiles"] = df["smiles"].astype(str).str.strip()
    df["logS"] = pd.to_numeric(df["logS"], errors="coerce")

    df = df.dropna(subset=["smiles", "logS"])
    df = df[df["smiles"].str.len() > 0]
    df = df.drop_duplicates(subset=["smiles"], keep="first").reset_index(drop=True)

    logger.info("After cleaning: shape=%s", df.shape)
    return df, "smiles", "logS"


def load_and_clean(path: Optional[Path] = None) -> pd.DataFrame:
    """Convenience: load raw data and return cleaned dataframe."""
    raw = load_raw_dataset(path)
    cleaned, _, _ = clean_dataset(raw)
    return cleaned
