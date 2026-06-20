from __future__ import annotations

import numpy as np

from qsm_recon.dipole import dipole_kernel, forward_field
from qsm_recon.inversion import regularized_inversion
from qsm_recon.postprocess import reference_and_clip


def test_synthetic_qsm_phantom_correlates_with_truth():
    shape = (24, 24, 20)
    grid = np.indices(shape).astype(float)
    center = np.array(shape)[:, None, None, None] / 2
    r2 = np.sum(((grid - center) / np.array([7, 7, 6])[:, None, None, None]) ** 2, axis=0)
    mask = r2 < 1
    chi = np.zeros(shape, dtype=np.float32)
    chi[mask] = 0.04
    chi[10:14, 10:14, 8:11] = -0.25
    kernel = dipole_kernel(shape, (1.0, 1.0, 1.2))
    field = forward_field(chi, kernel)
    mag = mask.astype(np.float32) * 1000
    recon, _ = regularized_inversion(field, mask, (1.0, 1.0, 1.2), mag)
    recon = reference_and_clip(recon, mask, mag)
    assert recon.shape == chi.shape
    assert np.all(np.isfinite(recon))
    corr = np.corrcoef(chi[mask].ravel(), recon[mask].ravel())[0, 1]
    assert corr > 0.35
