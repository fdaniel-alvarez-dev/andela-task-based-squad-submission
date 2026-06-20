"""Command line docking workflow for the pharmacophore alignment assessment."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .align import apply_transform, choose_promising_transforms, generate_alignment_transforms
from .features import detect_feature_atoms
from .io_utils import load_targets, write_sdf
from .scoring import ClashResult, ScoreResult, check_clashes, score_pose


DEFAULT_INPUT = "/root/data/targets.json"
DEFAULT_OUTPUT = "/root/results/docked_poses.sdf"
DEFAULT_CONFORMERS = {
    "target_1": 300,
    "target_2": 300,
    "target_3": 400,
    "target_4": 1200,
    "target_5": 1000,
}


@dataclass
class Pose:
    mol: Chem.Mol
    coords: np.ndarray
    score: ScoreResult
    clash: ClashResult
    conformer_id: int
    seed_size: int
    fallback_used: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Align ligands to geometric pharmacophore targets.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Target JSON path.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output SDF path.")
    parser.add_argument("--seed", type=int, default=42, help="RDKit ETKDG random seed.")
    parser.add_argument("--max-confs", type=int, default=None, help="Override conformer count for every target.")
    parser.add_argument("--verbose", action="store_true", help="Print per-target progress and scores.")
    parser.add_argument("--strict", action="store_true", help="Fail if a target only has a clash fallback pose.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    targets = load_targets(args.input)
    output_mols: list[Chem.Mol] = []

    for target_id, target in targets.items():
        conf_count = args.max_confs if args.max_confs is not None else DEFAULT_CONFORMERS.get(target_id, 500)
        if args.verbose:
            print(f"{target_id}: embedding up to {conf_count} conformers", flush=True)
        pose = dock_target(target_id, target, conf_count, args.seed, args.verbose)
        if args.strict and not pose.clash.passes:
            raise RuntimeError(f"{target_id}: no clash-free pose found in strict mode.")
        output_mols.append(build_output_mol(target_id, target, pose))
        if args.verbose:
            status = "pass" if pose.clash.passes else "fallback"
            print(
                f"{target_id}: score={pose.score.score:.4f}/{pose.score.max_score:.4f} "
                f"fraction={pose.score.score_fraction:.3f} min_excl={pose.clash.min_distance:.3f} {status}"
            )

    write_sdf(output_mols, args.output)
    if args.verbose:
        print(f"wrote {len(output_mols)} poses to {args.output}")


def dock_target(
    target_id: str,
    target: Mapping[str, object],
    max_confs: int,
    seed: int,
    verbose: bool = False,
) -> Pose:
    base_mol = Chem.MolFromSmiles(str(target["smiles"]))
    if base_mol is None:
        raise ValueError(f"{target_id}: RDKit could not parse SMILES.")

    work_mol = Chem.AddHs(base_mol)
    conformer_ids = embed_conformers(work_mol, max_confs=max_confs, seed=seed)
    if not conformer_ids:
        raise RuntimeError(f"{target_id}: RDKit did not generate any conformers.")

    optimize_conformers(work_mol, conformer_ids)
    feature_atoms = detect_feature_atoms(work_mol)
    interaction_sites = target["interaction_sites"]  # type: ignore[index]
    excluded_volumes = target["excluded_volumes"]  # type: ignore[index]

    best_survivor: Pose | None = None
    best_any: Pose | None = None

    for ordinal, conf_id in enumerate(conformer_ids, start=1):
        coords = heavy_atom_coords(work_mol, conf_id, base_mol.GetNumAtoms())
        transforms = generate_alignment_transforms(
            coords,
            interaction_sites,  # type: ignore[arg-type]
            feature_atoms,
            max_transforms=180 if target_id in {"target_4", "target_5"} else 140,
            top_sites=8,
            atoms_per_site=6,
        )
        for _, transform, transformed in choose_promising_transforms(
            coords,
            transforms,
            interaction_sites,  # type: ignore[arg-type]
            feature_atoms,
            keep=50,
        ):
            score = score_pose(transformed, interaction_sites, feature_atoms)  # type: ignore[arg-type]
            clash = check_clashes(transformed, excluded_volumes)  # type: ignore[arg-type]
            pose = Pose(
                mol=base_mol,
                coords=transformed,
                score=score,
                clash=clash,
                conformer_id=int(conf_id),
                seed_size=transform.seed_size,
                fallback_used=not clash.passes,
            )
            best_any = better_pose(best_any, pose, allow_clashing=True)
            if clash.passes:
                pose.fallback_used = False
                best_survivor = better_pose(best_survivor, pose, allow_clashing=False)

        if verbose and ordinal % 100 == 0:
            current = best_survivor or best_any
            if current is not None:
                print(f"{target_id}: checked {ordinal} conformers, best score {current.score.score:.4f}", flush=True)

    if best_survivor is not None:
        return best_survivor
    if best_any is None:
        raise RuntimeError(f"{target_id}: alignment produced no candidate poses.")
    best_any.fallback_used = True
    return best_any


def better_pose(current: Pose | None, candidate: Pose, *, allow_clashing: bool) -> Pose:
    if current is None:
        return candidate
    if allow_clashing:
        key = (candidate.clash.passes, candidate.score.score, candidate.clash.min_distance)
        current_key = (current.clash.passes, current.score.score, current.clash.min_distance)
    else:
        key = (candidate.score.score, candidate.clash.min_distance)
        current_key = (current.score.score, current.clash.min_distance)
    return candidate if key > current_key else current


def embed_conformers(mol: Chem.Mol, *, max_confs: int, seed: int) -> list[int]:
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.pruneRmsThresh = 0.25
    params.numThreads = 0
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=int(max_confs), params=params)
    return [int(conf_id) for conf_id in ids]


def optimize_conformers(mol: Chem.Mol, conformer_ids: Sequence[int]) -> None:
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0, maxIters=250, mmffVariant="MMFF94s")
    else:
        AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=0, maxIters=250)


def heavy_atom_coords(mol: Chem.Mol, conf_id: int, heavy_count: int) -> np.ndarray:
    conf = mol.GetConformer(int(conf_id))
    return np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(heavy_count)],
        dtype=float,
    )


def build_output_mol(target_id: str, target: Mapping[str, object], pose: Pose) -> Chem.Mol:
    mol = Chem.Mol(pose.mol)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(True)
    for atom_id, xyz in enumerate(pose.coords):
        conf.SetAtomPosition(atom_id, tuple(float(v) for v in xyz))
    mol.AddConformer(conf, assignId=True)

    mol.SetProp("_Name", target_id)
    mol.SetProp("target_id", target_id)
    mol.SetProp("smiles", str(target["smiles"]))
    mol.SetProp("score", f"{pose.score.score:.8f}")
    mol.SetProp("max_score", f"{pose.score.max_score:.8f}")
    mol.SetProp("score_fraction", f"{pose.score.score_fraction:.8f}")
    mol.SetProp("min_exclusion_distance", f"{pose.clash.min_distance:.8f}")
    mol.SetProp("passes_clash_filter", str(bool(pose.clash.passes)))
    mol.SetProp("fallback_used", str(bool(pose.fallback_used)))
    mol.SetProp("conformer_id", str(pose.conformer_id))
    mol.SetProp("alignment_seed_size", str(pose.seed_size))
    mol.SetProp("site_contributions", json.dumps([c.__dict__ for c in pose.score.contributions]))
    return mol


if __name__ == "__main__":
    main()
