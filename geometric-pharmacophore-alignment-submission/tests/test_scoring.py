import math

import numpy as np

from src.scoring import score_pose


def test_exact_scoring_formula():
    coords = np.array([[1.25, 0.0, 0.0]])
    sites = [{"family": "Acceptor", "x": 0.0, "y": 0.0, "z": 0.0, "weight": 2.0}]
    result = score_pose(coords, sites, {"Acceptor": {0}})
    assert result.score == math.exp(-1.0) * 2.0


def test_zero_contribution_when_family_is_absent():
    coords = np.array([[0.0, 0.0, 0.0]])
    sites = [{"family": "Donor", "x": 0.0, "y": 0.0, "z": 0.0, "weight": 3.0}]
    result = score_pose(coords, sites, {"Acceptor": {0}, "Donor": set()})
    assert result.score == 0.0
    assert result.contributions[0].distance is None


def test_closer_compatible_atom_scores_higher():
    sites = [{"family": "Hydrophobe", "x": 0.0, "y": 0.0, "z": 0.0, "weight": 1.0}]
    close = score_pose(np.array([[0.2, 0.0, 0.0]]), sites, {"Hydrophobe": {0}})
    far = score_pose(np.array([[2.0, 0.0, 0.0]]), sites, {"Hydrophobe": {0}})
    assert close.score > far.score


def test_max_score_and_score_fraction():
    coords = np.array([[0.0, 0.0, 0.0]])
    sites = [
        {"family": "Acceptor", "x": 0.0, "y": 0.0, "z": 0.0, "weight": 1.5},
        {"family": "Donor", "x": 9.0, "y": 0.0, "z": 0.0, "weight": 2.5},
    ]
    result = score_pose(coords, sites, {"Acceptor": {0}, "Donor": set()})
    assert result.max_score == 4.0
    assert result.score == 1.5
    assert result.score_fraction == 0.375
