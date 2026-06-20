"""Scoring and steric clash utilities for pharmacophore poses."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np


SUPPORTED_FAMILIES = {"Donor", "Acceptor", "Hydrophobe", "Aromatic"}
SCORE_SIGMA = 1.25
CLASH_THRESHOLD = 1.10


@dataclass(frozen=True)
class SiteContribution:
    family: str
    weight: float
    distance: float | None
    contribution: float


@dataclass(frozen=True)
class ScoreResult:
    score: float
    max_score: float
    score_fraction: float
    contributions: tuple[SiteContribution, ...]


@dataclass(frozen=True)
class ClashResult:
    passes: bool
    min_distance: float
    threshold: float = CLASH_THRESHOLD


def site_point(site: Mapping[str, object]) -> np.ndarray:
    """Return an interaction-site or exclusion-volume center as a float vector."""
    return np.array([float(site["x"]), float(site["y"]), float(site["z"])], dtype=float)


def score_pose(
    coords: np.ndarray,
    interaction_sites: Sequence[Mapping[str, object]],
    feature_atoms: Mapping[str, set[int]],
) -> ScoreResult:
    """Score a transformed heavy-atom pose with the official formula.

    Each site contributes against the nearest ligand atom in the same family. If the
    ligand has no atom in that family, the site contributes zero.
    """
    coords = np.asarray(coords, dtype=float)
    max_score = float(sum(float(site["weight"]) for site in interaction_sites))
    contributions: list[SiteContribution] = []
    score = 0.0

    for site in interaction_sites:
        family = str(site["family"])
        weight = float(site["weight"])
        atoms = sorted(feature_atoms.get(family, set()))
        if not atoms:
            contributions.append(SiteContribution(family, weight, None, 0.0))
            continue

        point = site_point(site)
        distances = np.linalg.norm(coords[atoms] - point, axis=1)
        distance = float(np.min(distances))
        contribution = weight * math.exp(-((distance / SCORE_SIGMA) ** 2))
        score += contribution
        contributions.append(SiteContribution(family, weight, distance, contribution))

    fraction = score / max_score if max_score > 0 else 0.0
    return ScoreResult(float(score), max_score, float(fraction), tuple(contributions))


def min_exclusion_distance(
    coords: np.ndarray,
    excluded_volumes: Sequence[Mapping[str, object]],
) -> float:
    """Return the nearest heavy-atom distance to any exclusion center."""
    coords = np.asarray(coords, dtype=float)
    if coords.size == 0 or not excluded_volumes:
        return float("inf")

    centers = np.array([site_point(volume) for volume in excluded_volumes], dtype=float)
    distances = np.linalg.norm(coords[:, None, :] - centers[None, :, :], axis=2)
    return float(np.min(distances))


def check_clashes(
    coords: np.ndarray,
    excluded_volumes: Sequence[Mapping[str, object]],
    threshold: float = CLASH_THRESHOLD,
) -> ClashResult:
    """Reject a pose if any heavy atom is inside the hard exclusion threshold."""
    nearest = min_exclusion_distance(coords, excluded_volumes)
    return ClashResult(passes=nearest >= threshold, min_distance=nearest, threshold=threshold)
