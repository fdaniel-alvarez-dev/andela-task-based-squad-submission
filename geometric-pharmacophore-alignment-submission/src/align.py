"""Deterministic geometric alignment of ligand features to pharmacophore sites."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Iterable, Mapping, Sequence

import numpy as np

from .scoring import score_pose, site_point


@dataclass(frozen=True)
class Transform:
    rotation: np.ndarray
    translation: np.ndarray
    seed_size: int
    seed_pairs: tuple[tuple[int, int], ...]


def kabsch(moving: np.ndarray, fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return rotation and translation mapping moving points onto fixed points."""
    moving = np.asarray(moving, dtype=float)
    fixed = np.asarray(fixed, dtype=float)
    if moving.shape != fixed.shape or moving.ndim != 2 or moving.shape[1] != 3:
        raise ValueError("Kabsch inputs must both have shape (n, 3).")

    moving_centroid = moving.mean(axis=0)
    fixed_centroid = fixed.mean(axis=0)
    moving_centered = moving - moving_centroid
    fixed_centered = fixed - fixed_centroid
    covariance = moving_centered.T @ fixed_centered
    u, _, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        correction[2, 2] = -1.0
    rotation = vt.T @ correction @ u.T
    translation = fixed_centroid - moving_centroid @ rotation.T
    return rotation, translation


def apply_transform(coords: np.ndarray, transform: Transform | tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Apply a rigid transform to an array of coordinates."""
    if isinstance(transform, Transform):
        rotation, translation = transform.rotation, transform.translation
    else:
        rotation, translation = transform
    return np.asarray(coords, dtype=float) @ rotation.T + translation


def generate_alignment_transforms(
    coords: np.ndarray,
    interaction_sites: Sequence[Mapping[str, object]],
    feature_atoms: Mapping[str, set[int]],
    *,
    max_transforms: int = 250,
    top_sites: int = 8,
    atoms_per_site: int = 8,
) -> list[Transform]:
    """Build bounded 4-point and 3-point Kabsch alignment candidates.

    Sites are considered by descending weight. For each site we keep nearby
    compatible atoms as candidates, then enumerate unique site-to-atom seeds.
    """
    coords = np.asarray(coords, dtype=float)
    ranked_site_ids = sorted(
        range(len(interaction_sites)),
        key=lambda i: float(interaction_sites[i]["weight"]),
        reverse=True,
    )[:top_sites]

    site_atom_options: dict[int, list[int]] = {}
    for site_id in ranked_site_ids:
        site = interaction_sites[site_id]
        family = str(site["family"])
        atoms = sorted(feature_atoms.get(family, set()))
        if not atoms:
            continue
        point = site_point(site)
        atoms = sorted(atoms, key=lambda atom_id: float(np.linalg.norm(coords[atom_id] - point)))
        site_atom_options[site_id] = atoms[:atoms_per_site]

    transforms: list[Transform] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for seed_size in (4, 3):
        for site_ids in combinations(site_atom_options.keys(), seed_size):
            option_lists = [site_atom_options[site_id] for site_id in site_ids]
            for atom_ids in product(*option_lists):
                if len(set(atom_ids)) != seed_size:
                    continue
                seed_pairs = tuple(zip(site_ids, atom_ids, strict=True))
                key = tuple(sorted(seed_pairs))
                if key in seen:
                    continue
                seen.add(key)
                moving = np.array([coords[atom_id] for _, atom_id in seed_pairs], dtype=float)
                fixed = np.array([site_point(interaction_sites[site_id]) for site_id, _ in seed_pairs], dtype=float)
                if _is_degenerate(moving) or _is_degenerate(fixed):
                    continue
                rotation, translation = kabsch(moving, fixed)
                transforms.append(Transform(rotation, translation, seed_size, seed_pairs))
                if len(transforms) >= max_transforms:
                    return transforms

    if not transforms:
        transforms.extend(_fallback_transforms(coords, interaction_sites, feature_atoms))
    return transforms[:max_transforms]


def _fallback_transforms(
    coords: np.ndarray,
    interaction_sites: Sequence[Mapping[str, object]],
    feature_atoms: Mapping[str, set[int]],
) -> Iterable[Transform]:
    """Yield simple translation candidates if no 3D seed can be built."""
    identity = np.eye(3)
    for site_id in sorted(range(len(interaction_sites)), key=lambda i: float(interaction_sites[i]["weight"]), reverse=True):
        family = str(interaction_sites[site_id]["family"])
        for atom_id in sorted(feature_atoms.get(family, set()))[:12]:
            translation = site_point(interaction_sites[site_id]) - coords[atom_id]
            yield Transform(identity, translation, 1, ((site_id, atom_id),))


def _is_degenerate(points: np.ndarray) -> bool:
    centered = points - points.mean(axis=0)
    return np.linalg.matrix_rank(centered, tol=1e-4) < 2


def choose_promising_transforms(
    coords: np.ndarray,
    transforms: Sequence[Transform],
    interaction_sites: Sequence[Mapping[str, object]],
    feature_atoms: Mapping[str, set[int]],
    *,
    keep: int = 80,
) -> list[tuple[float, Transform, np.ndarray]]:
    """Pre-score transforms so the caller can clash-check the strongest poses first."""
    scored = []
    for transform in transforms:
        transformed = apply_transform(coords, transform)
        result = score_pose(transformed, interaction_sites, feature_atoms)
        scored.append((result.score, transform, transformed))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:keep]
