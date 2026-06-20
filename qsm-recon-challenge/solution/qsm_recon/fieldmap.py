from __future__ import annotations

import numpy as np

from .utils import finite_array, robust_scale


GAMMA_HZ_PER_T = 42.57747892e6
B0_T = 7.0


def weighted_phase_fit(phase_unwrapped: np.ndarray, magnitude: np.ndarray, tes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phase = np.asarray(phase_unwrapped, dtype=np.float64)
    mag = np.maximum(np.asarray(magnitude, dtype=np.float64), 0.0)
    tes = np.asarray(tes, dtype=np.float64)
    if phase.shape[-1] != tes.size:
        raise ValueError(f"Phase echoes ({phase.shape[-1]}) do not match TE count ({tes.size}).")
    mag_scale = np.percentile(mag[np.isfinite(mag)], 95) if np.any(np.isfinite(mag)) else 1.0
    weights = np.clip(mag / max(mag_scale, 1e-6), 0.0, 1.0) ** 2
    weights = np.where(np.isfinite(phase), weights, 0.0)
    phase = np.nan_to_num(phase)
    sw = np.sum(weights, axis=-1)
    sx = np.sum(weights * tes, axis=-1)
    sy = np.sum(weights * phase, axis=-1)
    sxx = np.sum(weights * tes * tes, axis=-1)
    sxy = np.sum(weights * phase * tes, axis=-1)
    denom = sw * sxx - sx * sx
    slope = np.zeros(phase.shape[:3], dtype=np.float64)
    intercept = np.zeros_like(slope)
    ok = denom > 1e-16
    slope[ok] = (sw[ok] * sxy[ok] - sx[ok] * sy[ok]) / denom[ok]
    intercept[ok] = (sy[ok] - slope[ok] * sx[ok]) / np.maximum(sw[ok], 1e-12)
    fit = slope[..., None] * tes + intercept[..., None]
    residual = np.sqrt(np.sum(weights * (phase - fit) ** 2, axis=-1) / np.maximum(sw, 1e-12))
    return finite_array(slope), finite_array(residual), finite_array(weights)


def slope_to_field_ppm(slope_rad_s: np.ndarray, b0_t: float = B0_T, gamma_hz_per_t: float = GAMMA_HZ_PER_T) -> np.ndarray:
    frequency_hz = np.asarray(slope_rad_s, dtype=np.float64) / (2.0 * np.pi)
    ppm = frequency_hz / (gamma_hz_per_t * b0_t) * 1e6
    return finite_array(ppm)


def clean_field_outliers(field_ppm: np.ndarray, mask: np.ndarray, residual: np.ndarray | None = None) -> np.ndarray:
    field = np.asarray(field_ppm, dtype=np.float64).copy()
    med, scale = robust_scale(field, mask)
    lo, hi = med - 8.0 * scale, med + 8.0 * scale
    bad = (field < lo) | (field > hi) | ~np.isfinite(field)
    if residual is not None and np.any(mask):
        rmed, rscale = robust_scale(residual, mask)
        bad |= np.asarray(residual) > rmed + 8.0 * rscale
    field[bad & mask] = np.clip(field[bad & mask], lo, hi)
    field[~mask] = 0.0
    return finite_array(field)
