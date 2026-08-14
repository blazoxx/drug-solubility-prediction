# AI-Powered Drug Solubility Prediction

Predict aqueous solubility of drug-like molecules from their SMILES representation using molecular descriptors, Morgan fingerprints, and scikit-learn regression models.

## Project Overview

Aqueous solubility is a critical physicochemical property in pharmaceutical development. Poor solubility limits oral bioavailability and can halt drug candidates during lead optimization. Computational solubility prediction from molecular structure enables early screening before costly synthesis and experimental assays.

This project builds a reproducible machine learning pipeline on the **Delaney ESOL** benchmark dataset and exposes predictions through a Streamlit web application.

## Problem Statement

Given a molecule's SMILES string, predict its experimentally measured **log solubility in mol/L** (logS) in water.

## Approach

```
Dataset (Delaney ESOL)
  → preprocessing & cleaning
  → RDKit descriptors + Morgan fingerprints (ECFP)
  → EDA
  → train / validation / test split (70 / 15 / 15)
  → baseline model comparison + cross-validation
  → hyperparameter tuning (best tree model)
  → held-out test evaluation
  → model persistence + Streamlit inference app
```

## Tech Stack

- Python 3.11+
- Pandas, NumPy
- RDKit (molecular parsing, descriptors, fingerprints)
- Scikit-learn (regression, CV, tuning)
- Matplotlib, Seaborn (EDA)
- Joblib (model persistence)
- Streamlit (interactive app)
- Jupyter (EDA notebook)

## Architecture

```mermaid
flowchart LR
    A[Delaney ESOL CSV] --> B[data.py]
    B --> C[features.py]
    C --> D[train.py]
    D --> E[models/solubility_model.joblib]
    E --> F[predict.py]
    F --> G[app.py Streamlit]
    D --> H[reports/figures]
```

| Module | Role |
|--------|------|
| `src/data.py` | Download, load, clean ESOL dataset |
| `src/features.py` | RDKit descriptors + Morgan fingerprints |
| `src/train.py` | Model comparison, tuning, persistence |
| `src/evaluate.py` | MAE, RMSE, R² metrics |
| `src/predict.py` | Inference from SMILES |
| `app.py` | Streamlit UI |

## Dataset

**Source:** [Delaney ESOL / MoleculeNet](https://moleculenet.org/datasets-1) aqueous solubility benchmark.

- **Download URL:** `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv`
- **Target:** `measured log solubility in mols per litre` (logS)
- **Input:** SMILES strings
- **Usable samples after cleaning:** 1,123 molecules

The dataset is downloaded automatically on first run to `data/raw/delaney.csv`.

## Features

For each valid SMILES:

| Type | Features |
|------|----------|
| RDKit descriptors (8) | MolWt, MolLogP, TPSA, H-bond donors/acceptors, rotatable bonds, ring count, heavy atom count |
| Morgan fingerprint | radius=2, 2048 bits |
| **Total** | **2,056 features** |

## Models

Three regression models are compared:

1. **Ridge Regression** (scaled features) — linear baseline with L2 regularization
2. **Random Forest Regressor** — non-linear ensemble, handles mixed descriptor/fingerprint inputs
3. **Gradient Boosting Regressor** — sequential tree boosting

The best model by **5-fold CV RMSE on training data** is tuned with `RandomizedSearchCV`, then evaluated once on the held-out test set.

## Evaluation

Metrics from the executed training run (`models/metrics.json`):

### Model comparison (CV + validation)

| Model | CV MAE | CV RMSE | CV R² | Val MAE | Val RMSE | Val R² |
|-------|--------|---------|-------|---------|----------|--------|
| Random Forest | 0.499 | 0.683 | 0.890 | 0.532 | 0.698 | 0.890 |
| Gradient Boosting | 0.535 | 0.708 | 0.881 | 0.510 | 0.670 | 0.898 |
| Ridge Regression* | 0.859 | 1.148 | 0.690 | 0.792 | 1.088 | 0.732 |

\*Linear baseline implemented as Ridge (L2-regularized) on scaled descriptors + fingerprints.

### Best model: Random Forest (tuned)

**Tuning best params:**
- `n_estimators=300`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=2`
- **Best CV RMSE:** 0.683

### Held-out test set (evaluated once)

| Metric | Value |
|--------|-------|
| **MAE** | **0.559** |
| **RMSE** | **0.822** |
| **R²** | **0.856** |

## How to Run

### 1. Create environment

```bash
cd drug-solubility-ml
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Train model

```bash
python -m src.train
```

Outputs:
- `models/solubility_model.joblib`
- `models/metrics.json`
- `models/model_comparison.csv`
- `reports/figures/feature_importance.png`

### 3. Predict from Python

```python
from src.predict import predict_solubility

result = predict_solubility("CC(=O)Oc1ccccc1C(=O)O")  # Aspirin
print(result["predicted_logS"])
```

### 4. Launch Streamlit app

```bash
streamlit run app.py
```

### 5. Run tests

```bash
pytest tests/ -v
```

### 6. EDA notebook

```bash
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

## Example

After training, prediction for **Aspirin** (`CC(=O)Oc1ccccc1C(=O)O`):

```
predicted_logS: -1.815
interpretation: Moderate solubility (-3 ≤ logS < -1)
```

Other examples (from executed run):

| Molecule | SMILES | Predicted logS |
|----------|--------|----------------|
| Caffeine | `CN1C=NC2=C1C(=O)N(C(=O)N2C)C` | -1.232 |
| Ibuprofen | `CC(C)Cc1ccc(cc1)C(C)C(=O)O` | -3.477 |

## Limitations

- **Not a substitute for experiments** — predictions guide prioritization; experimental solubility measurement remains the gold standard.
- **Small benchmark dataset** — ESOL has ~1,100 compounds; models may not generalize to diverse chemical space.
- **Single dataset domain** — trained only on Delaney ESOL; external validation on proprietary or orthogonal datasets is recommended.
- **2D representation** — SMILES-based descriptors and fingerprints ignore 3D conformation, crystal packing, and pH-dependent ionization effects.
- **No uncertainty estimates** — point predictions only; confidence intervals are not provided.

## Future Improvements

- Larger pharmaceutical solubility datasets (e.g., AqSolDB)
- Graph neural networks on molecular graphs
- Ensemble stacking of RF + GBM
- Conformal prediction / uncertainty quantification
- External validation on held-out scaffolds
- Model monitoring and drift detection in production

## License

MIT — see [LICENSE](LICENSE).
"# drug-solubility-prediction" 
