"""Ligand pharmacophore feature detection."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures


FAMILY_MAP = {
    "Donor": "Donor",
    "Acceptor": "Acceptor",
    "Hydrophobe": "Hydrophobe",
    "Aromatic": "Aromatic",
    "LumpedHydrophobe": "Hydrophobe",
}
CHALLENGE_FAMILIES = ("Donor", "Acceptor", "Hydrophobe", "Aromatic")


@lru_cache(maxsize=1)
def _feature_factory() -> ChemicalFeatures.FreeChemicalFeatureFactory:
    fdef = Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"
    return ChemicalFeatures.BuildFeatureFactory(str(fdef))


def detect_feature_atoms(mol: Chem.Mol) -> dict[str, set[int]]:
    """Return challenge feature families mapped to heavy atom indices.

    RDKit's feature factory is used first. Simple atom rules are then added as a
    fallback so feature coverage remains useful for unusual molecules or fdef gaps.
    """
    features: dict[str, set[int]] = {family: set() for family in CHALLENGE_FAMILIES}
    heavy_count = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)

    try:
        for feature in _feature_factory().GetFeaturesForMol(mol):
            family = FAMILY_MAP.get(feature.GetFamily())
            if family is None:
                continue
            for atom_id in feature.GetAtomIds():
                atom = mol.GetAtomWithIdx(int(atom_id))
                if atom.GetAtomicNum() > 1 and int(atom_id) < heavy_count:
                    features[family].add(int(atom_id))
    except Exception:
        pass

    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        atomic_num = atom.GetAtomicNum()
        if atomic_num <= 1 or idx >= heavy_count:
            continue

        symbol = atom.GetSymbol()
        if symbol in {"N", "O"} and atom.GetTotalNumHs() > 0:
            features["Donor"].add(idx)
        if symbol in {"N", "O", "S"} and atom.GetFormalCharge() <= 0:
            features["Acceptor"].add(idx)
        if symbol in {"C", "F", "Cl", "Br", "I"}:
            features["Hydrophobe"].add(idx)
        if atom.GetIsAromatic():
            features["Aromatic"].add(idx)

    return features
