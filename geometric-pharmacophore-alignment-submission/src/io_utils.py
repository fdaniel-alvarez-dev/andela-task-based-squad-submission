"""Input validation and SDF writing helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from rdkit import Chem

from .scoring import SUPPORTED_FAMILIES


REQUIRED_MOL_PROPS = (
    "target_id",
    "smiles",
    "score",
    "max_score",
    "score_fraction",
    "min_exclusion_distance",
    "passes_clash_filter",
    "fallback_used",
)


def load_targets(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load and validate target JSON while preserving the source key order."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if not isinstance(raw, dict):
        raise ValueError("Target file must contain a JSON object keyed by target id.")

    targets: dict[str, dict[str, Any]] = {}
    for target_id, target in raw.items():
        if not isinstance(target, dict):
            raise ValueError(f"{target_id}: target entry must be an object.")
        _validate_target(target_id, target)
        targets[target_id] = target
    return targets


def _validate_target(target_id: str, target: Mapping[str, Any]) -> None:
    required = ("smiles", "interaction_sites", "excluded_volumes")
    for field in required:
        if field not in target:
            raise ValueError(f"{target_id}: missing required field '{field}'.")

    if not isinstance(target["smiles"], str) or not target["smiles"].strip():
        raise ValueError(f"{target_id}: smiles must be a non-empty string.")

    sites = target["interaction_sites"]
    if not isinstance(sites, list) or not sites:
        raise ValueError(f"{target_id}: interaction_sites must be a non-empty list.")
    for index, site in enumerate(sites):
        _validate_point(target_id, f"interaction_sites[{index}]", site, require_weight=True)
        family = site["family"]
        if family not in SUPPORTED_FAMILIES:
            raise ValueError(f"{target_id}: unsupported interaction family '{family}'.")

    volumes = target["excluded_volumes"]
    if not isinstance(volumes, list):
        raise ValueError(f"{target_id}: excluded_volumes must be a list.")
    for index, volume in enumerate(volumes):
        _validate_point(target_id, f"excluded_volumes[{index}]", volume, require_weight=False)
        if "radius" in volume and float(volume["radius"]) <= 0:
            raise ValueError(f"{target_id}: excluded volume radius must be positive.")


def _validate_point(target_id: str, label: str, item: Any, require_weight: bool) -> None:
    if not isinstance(item, dict):
        raise ValueError(f"{target_id}: {label} must be an object.")
    keys = ("x", "y", "z")
    if require_weight:
        keys = ("family", "x", "y", "z", "weight")
    for key in keys:
        if key not in item:
            raise ValueError(f"{target_id}: {label} missing '{key}'.")
    for key in ("x", "y", "z"):
        float(item[key])
    if require_weight:
        float(item["weight"])


def write_sdf(molecules: list[Chem.Mol], output_path: str | Path) -> None:
    """Write output molecules to SDF and fail if RDKit cannot serialize them."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(output_path))
    if writer is None:
        raise OSError(f"Could not open SDF writer for {output_path}.")
    try:
        for mol in molecules:
            missing = [prop for prop in REQUIRED_MOL_PROPS if not mol.HasProp(prop)]
            if missing:
                raise ValueError(f"Molecule missing required SDF properties: {missing}")
            writer.write(mol)
    finally:
        writer.close()
