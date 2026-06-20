from __future__ import annotations

import numpy as np

from qsm_recon.phase import normalize_phase, unwrap_phase_series


def test_phase_normalization_keeps_radians():
    x = np.linspace(-np.pi, np.pi, 27).reshape(3, 3, 3)
    out = normalize_phase(x)
    assert np.allclose(out, x.astype(np.float32), atol=1e-6)


def test_phase_normalization_integer_scaled():
    x = np.linspace(-4096, 4096, 27).reshape(3, 3, 3)
    out = normalize_phase(x)
    assert np.max(out) <= np.pi + 1e-5
    assert np.min(out) >= -np.pi - 1e-5


def test_unwrap_series_shape_and_finite():
    base = np.linspace(-4 * np.pi, 4 * np.pi, 8)[:, None, None]
    phase = np.angle(np.exp(1j * np.repeat(base, 8, axis=1).repeat(8, axis=2)))
    series = np.stack([phase, phase + 0.2], axis=-1)
    mask = np.ones(phase.shape, dtype=bool)
    out = unwrap_phase_series(series, mask)
    assert out.shape == series.shape
    assert np.all(np.isfinite(out))
