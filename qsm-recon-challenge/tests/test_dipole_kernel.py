from __future__ import annotations

import numpy as np

from qsm_recon.dipole import dipole_kernel


def test_dipole_kernel_contract_and_singularity():
    kernel = dipole_kernel((8, 9, 10), (1.0, 1.2, 2.0))
    assert kernel.shape == (8, 9, 10)
    assert np.all(np.isfinite(kernel))
    assert kernel[0, 0, 0] == 0.0


def test_dipole_kernel_respects_anisotropy():
    iso = dipole_kernel((8, 8, 8), (1.0, 1.0, 1.0))
    aniso = dipole_kernel((8, 8, 8), (1.0, 1.0, 2.0))
    assert not np.allclose(iso, aniso)
