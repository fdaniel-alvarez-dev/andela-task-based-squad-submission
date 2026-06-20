from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from qsm_recon.dipole import dipole_kernel, forward_field
from qsm_recon.io import discover_bids
from qsm_recon.cli import run_qsm

from conftest import write_nifti


def make_dataset(anat: Path, shape=(16, 16, 12)):
    anat.mkdir(parents=True)
    tes = np.array([0.004, 0.012, 0.020, 0.028])
    grid = np.indices(shape).astype(float)
    center = np.array(shape)[:, None, None, None] / 2
    mask = np.sum(((grid - center) / np.array([5, 5, 4])[:, None, None, None]) ** 2, axis=0) < 1
    chi = np.zeros(shape, dtype=np.float32)
    chi[mask] = 0.03
    chi[7:9, 7:9, 5:7] = -0.18
    field = forward_field(chi, dipole_kernel(shape, (1, 1, 1)))
    slope = field / 1e6 * 42.57747892e6 * 7.0 * 2 * np.pi
    phase = np.stack([np.angle(np.exp(1j * slope * te)) for te in tes], axis=-1)
    mag = np.stack([(mask.astype(float) * 1000 + 20) * np.exp(-te / 0.05) for te in tes], axis=-1)
    write_nifti(anat / "sub-1_echo-all_part-mag_MEGRE.nii", mag)
    write_nifti(anat / "sub-1_echo-all_part-phase_MEGRE.nii", phase, meta={"EchoTime": tes.tolist()})
    return chi


def test_output_contract(tmp_path):
    import nibabel as nib

    anat = tmp_path / "data" / "sub-1" / "anat"
    make_dataset(anat)
    out = tmp_path / "data" / "derivatives" / "qsm" / "sub-1" / "anat" / "sub-1_MEGRE_Chimap.nii"
    run_qsm(anat, out)
    img = nib.load(str(out))
    data = np.asanyarray(img.dataobj)
    series = discover_bids(anat)
    assert out.exists()
    assert data.shape == series.magnitude.shape[:3]
    assert np.allclose(img.affine, series.affine)
    assert np.all(np.isfinite(data))
    assert np.max(np.abs(data)) < 20


def test_validation_script_accepts_nonstandard_path(tmp_path):
    anat = tmp_path / "data" / "sub-1" / "anat"
    make_dataset(anat)
    out = tmp_path / "data" / "derivatives" / "qsm" / "sub-1" / "anat" / "sub-1_MEGRE_Chimap.nii"
    run_qsm(anat, out)
    script = Path(__file__).resolve().parents[1] / "scripts" / "validate_outputs.py"
    subprocess.run([sys.executable, str(script), "--output", str(out), "--allow-nonstandard-path"], check=True)
