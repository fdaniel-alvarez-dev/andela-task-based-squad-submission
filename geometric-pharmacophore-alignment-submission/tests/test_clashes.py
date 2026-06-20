import numpy as np

from src.scoring import CLASH_THRESHOLD, check_clashes, min_exclusion_distance


def test_no_clash_when_all_atoms_are_outside_threshold():
    coords = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    volumes = [{"x": 0.0, "y": 0.0, "z": 0.0, "radius": 1.2}]
    result = check_clashes(coords, volumes)
    assert result.passes
    assert result.min_distance == 2.0


def test_clash_when_one_atom_is_inside_threshold():
    coords = np.array([[1.09, 0.0, 0.0], [5.0, 0.0, 0.0]])
    volumes = [{"x": 0.0, "y": 0.0, "z": 0.0, "radius": 1.2}]
    result = check_clashes(coords, volumes)
    assert not result.passes
    assert result.min_distance == 1.09


def test_tolerance_boundary_uses_one_point_ten_angstrom_threshold():
    volumes = [{"x": 0.0, "y": 0.0, "z": 0.0, "radius": 1.2}]
    at_threshold = check_clashes(np.array([[CLASH_THRESHOLD, 0.0, 0.0]]), volumes)
    below_threshold = check_clashes(np.array([[CLASH_THRESHOLD - 0.001, 0.0, 0.0]]), volumes)
    assert at_threshold.passes
    assert not below_threshold.passes


def test_minimum_exclusion_distance_across_all_atoms_and_centers():
    coords = np.array([[4.0, 0.0, 0.0], [0.0, 2.5, 0.0]])
    volumes = [
        {"x": 0.0, "y": 0.0, "z": 0.0, "radius": 1.2},
        {"x": 0.0, "y": 2.0, "z": 0.0, "radius": 1.2},
    ]
    assert min_exclusion_distance(coords, volumes) == 0.5
