"""Validate a generated docked_poses.sdf file against the target JSON."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rdkit import Chem

from src.io_utils import REQUIRED_MOL_PROPS, load_targets
from src.scoring import CLASH_THRESHOLD, check_clashes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate pharmacophore docking output.")
    parser.add_argument("--input", required=True, help="Target JSON used for docking.")
    parser.add_argument("--sdf", required=True, help="Generated SDF file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    targets = load_targets(args.input)
    sdf_path = Path(args.sdf)
    if not sdf_path.exists():
        raise FileNotFoundError(f"Output SDF does not exist: {sdf_path}")

    mols = [mol for mol in Chem.SDMolSupplier(str(sdf_path), removeHs=False) if mol is not None]
    if len(mols) != len(targets):
        raise ValueError(f"Expected {len(targets)} molecules, found {len(mols)}.")

    for mol, (target_id, target) in zip(mols, targets.items(), strict=True):
        if mol.GetProp("target_id") != target_id:
            raise ValueError(f"Target order mismatch: expected {target_id}, found {mol.GetProp('target_id')}.")
        if mol.GetNumConformers() != 1:
            raise ValueError(f"{target_id}: molecule must contain exactly one conformer.")
        for prop in REQUIRED_MOL_PROPS:
            if not mol.HasProp(prop):
                raise ValueError(f"{target_id}: missing SDF property {prop}.")
        score = float(mol.GetProp("score"))
        if score < 0:
            raise ValueError(f"{target_id}: score must be non-negative.")
        coords = []
        conf = mol.GetConformer()
        for atom_id in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(atom_id)
            coords.append([pos.x, pos.y, pos.z])
        clash = check_clashes(coords, target["excluded_volumes"])
        declared = mol.GetProp("passes_clash_filter") == "True"
        if declared and not clash.passes:
            raise ValueError(f"{target_id}: declared clash-free but nearest exclusion is {clash.min_distance:.3f}.")
        if float(mol.GetProp("min_exclusion_distance")) + 1e-5 < min(clash.min_distance, CLASH_THRESHOLD):
            raise ValueError(f"{target_id}: min_exclusion_distance property is inconsistent.")

    print(f"validated {len(mols)} molecules in {sdf_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
