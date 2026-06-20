import json

import pytest
from rdkit import Chem

from src.dock import Pose, build_output_mol
from src.io_utils import REQUIRED_MOL_PROPS, load_targets, write_sdf
from src.scoring import ClashResult, ScoreResult


def test_json_target_loading_preserves_order(tmp_path):
    path = tmp_path / "targets.json"
    payload = {
        "target_b": _target("CC"),
        "target_a": _target("CO"),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    targets = load_targets(path)
    assert list(targets) == ["target_b", "target_a"]


def test_required_field_validation_works(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"target_1": {"smiles": "CC"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="interaction_sites"):
        load_targets(path)


def test_sdf_writing_creates_one_molecule_per_target(tmp_path):
    mols = [
        _output_mol("target_1", "CC"),
        _output_mol("target_2", "CO"),
    ]
    sdf = tmp_path / "poses.sdf"
    write_sdf(mols, sdf)
    loaded = [mol for mol in Chem.SDMolSupplier(str(sdf), removeHs=False) if mol is not None]
    assert [mol.GetProp("target_id") for mol in loaded] == ["target_1", "target_2"]


def test_output_molecules_contain_required_sdf_properties():
    mol = _output_mol("target_1", "CC")
    for prop in REQUIRED_MOL_PROPS:
        assert mol.HasProp(prop)


def _target(smiles):
    return {
        "smiles": smiles,
        "interaction_sites": [{"family": "Hydrophobe", "x": 0, "y": 0, "z": 0, "weight": 1}],
        "excluded_volumes": [],
    }


def _output_mol(target_id, smiles):
    base = Chem.MolFromSmiles(smiles)
    coords = []
    for atom_id in range(base.GetNumAtoms()):
        coords.append([float(atom_id), 0.0, 0.0])
    pose = Pose(
        mol=base,
        coords=coords,
        score=ScoreResult(1.0, 2.0, 0.5, ()),
        clash=ClashResult(True, 9.0),
        conformer_id=0,
        seed_size=3,
        fallback_used=False,
    )
    return build_output_mol(target_id, _target(smiles), pose)
