"""Streamlit app for drug solubility prediction."""

from __future__ import annotations

import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw

from src.predict import predict_solubility

st.set_page_config(page_title="Drug Solubility Prediction", page_icon="💊", layout="wide")

EXAMPLE_SMILES = {
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
}

st.title("AI-Powered Drug Solubility Prediction")
st.markdown(
    "Predict **aqueous solubility** of drug-like molecules using molecular "
    "descriptors, Morgan fingerprints, and machine learning."
)

col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("Examples")
    for name, smi in EXAMPLE_SMILES.items():
        if st.button(name, key=f"ex_{name}"):
            st.session_state["smiles_input"] = smi

with col1:
    smiles = st.text_input(
        "Enter SMILES",
        value=st.session_state.get("smiles_input", ""),
        placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O",
        key="smiles_input",
    )

if st.button("Predict Solubility", type="primary"):
    if not smiles.strip():
        st.warning("Please enter a SMILES string.")
    else:
        try:
            result = predict_solubility(smiles.strip())
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.stop()

        if not result["valid"]:
            st.error(result.get("error", "Invalid SMILES"))
        else:
            st.success(f"Predicted log solubility: **{result['predicted_logS']:.3f}** log(mol/L)")
            st.info(result["interpretation"])

            mol = Chem.MolFromSmiles(result["canonical_smiles"])
            if mol is not None:
                img = Draw.MolToImage(mol, size=(300, 300))
                st.image(img, caption="Molecular structure", width=300)

            st.subheader("Molecular Descriptors")
            desc = result["descriptors"]
            cols = st.columns(4)
            labels = [
                ("MolWt", "Molecular Weight"),
                ("MolLogP", "LogP"),
                ("TPSA", "TPSA"),
                ("NumHDonors", "H-bond Donors"),
                ("NumHAcceptors", "H-bond Acceptors"),
                ("NumRotatableBonds", "Rotatable Bonds"),
                ("RingCount", "Ring Count"),
                ("HeavyAtomCount", "Heavy Atoms"),
            ]
            for i, (key, label) in enumerate(labels):
                with cols[i % 4]:
                    st.metric(label, f"{desc[key]:.2f}" if isinstance(desc[key], float) else desc[key])

            st.caption(f"Canonical SMILES: `{result['canonical_smiles']}`")

st.divider()
st.caption(
    "Disclaimer: Predictions are computational estimates, not substitutes for "
    "experimental solubility measurements."
)
