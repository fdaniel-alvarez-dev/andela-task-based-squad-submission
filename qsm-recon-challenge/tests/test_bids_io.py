from __future__ import annotations

import numpy as np

from qsm_recon.io import DEFAULT_TES, discover_bids, echo_times_from_metadata

from conftest import write_nifti


def test_te_parsing_seconds_milliseconds_and_sorting(tmp_path):
    paths = []
    for echo, te in [(2, 12), (1, 0.004), (3, 20)]:
        path = tmp_path / f"sub-1_echo-{echo}_part-phase_MEGRE.nii"
        write_nifti(path, np.zeros((3, 3, 3)), meta={"EchoTime": te})
        paths.append(path)
    tes, warnings = echo_times_from_metadata(paths, 3)
    assert warnings == []
    assert np.allclose(tes, [0.004, 0.012, 0.020])


def test_te_fallback_warns(tmp_path):
    path = tmp_path / "phase.nii"
    write_nifti(path, np.zeros((3, 3, 3)))
    tes, warnings = echo_times_from_metadata([path], 4)
    assert np.allclose(tes, DEFAULT_TES)
    assert warnings


def test_discover_bids_4d(tmp_path):
    anat = tmp_path / "sub-1" / "anat"
    anat.mkdir(parents=True)
    mag = np.ones((4, 5, 6, 2), dtype=np.float32)
    phase = np.zeros_like(mag)
    write_nifti(anat / "sub-1_echo-all_part-mag_MEGRE.nii", mag)
    write_nifti(anat / "sub-1_echo-all_part-phase_MEGRE.nii", phase, meta={"EchoTime": [4, 12]})
    series = discover_bids(anat)
    assert series.magnitude.shape == (4, 5, 6, 2)
    assert np.allclose(series.tes, [0.004, 0.012])
    assert series.warnings == ()
