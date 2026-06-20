from __future__ import annotations

import numpy as np

from qsm_recon.fieldmap import weighted_phase_fit


def test_weighted_phase_fit_recovers_frequency():
    tes = np.array([0.004, 0.012, 0.020, 0.028])
    freq_hz = 31.5
    slope = 2 * np.pi * freq_hz
    shape = (3, 4, 5)
    phase = np.stack([slope * te + 0.1 for te in tes], axis=-1)
    phase = np.broadcast_to(phase, (*shape, len(tes))).copy()
    mag = np.ones_like(phase) * 100.0
    got, residual, _ = weighted_phase_fit(phase, mag, tes)
    assert np.allclose(got, slope, rtol=1e-5, atol=1e-5)
    assert float(np.max(residual)) < 1e-5


def test_weighted_phase_fit_downweights_low_magnitude_bad_echo():
    tes = np.array([0.004, 0.012, 0.020, 0.028])
    slope = 110.0
    phase = np.array([slope * te for te in tes], dtype=float)
    phase[-1] += 10.0
    phase = phase.reshape(1, 1, 1, 4)
    mag = np.array([100, 100, 100, 1], dtype=float).reshape(1, 1, 1, 4)
    got, _, _ = weighted_phase_fit(phase, mag, tes)
    assert abs(float(got[0, 0, 0]) - slope) < 1.0
