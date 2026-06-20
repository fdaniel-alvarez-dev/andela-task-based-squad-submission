from __future__ import annotations

import logging

import numpy as np

try:
    from skimage.restoration import unwrap_phase as skimage_unwrap_phase
except Exception:  # pragma: no cover
    skimage_unwrap_phase = None

from .utils import finite_array, robust_percentile


LOG = logging.getLogger("qsm_recon")


def normalize_phase(phase: np.ndarray) -> np.ndarray:
    arr = np.asarray(phase, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    p1, p99 = np.percentile(finite, [1, 99])
    max_abs = max(abs(p1), abs(p99), float(np.nanmax(np.abs(finite))))
    if max_abs <= np.pi * 1.25:
        rad = arr
    elif max_abs <= 4096 * 1.25:
        scale = np.pi / max_abs if max_abs > 2 * np.pi else 1.0
        rad = arr * scale
        LOG.warning("Phase looked integer-scaled; normalized using observed max %.3g.", max_abs)
    else:
        rad = np.angle(np.exp(1j * arr))
        LOG.warning("Phase dynamic range was unusual; wrapped values with complex angle.")
    rad = np.angle(np.exp(1j * rad))
    return finite_array(rad)


def unwrap_echo_phase(phase: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    work = np.asarray(phase, dtype=np.float64)
    if mask is not None:
        fill = float(np.median(work[np.asarray(mask, dtype=bool)])) if np.any(mask) else 0.0
        work = np.where(mask, work, fill)
    if skimage_unwrap_phase is not None:
        try:
            unwrapped = skimage_unwrap_phase(work)
        except Exception as exc:  # pragma: no cover
            LOG.warning("skimage unwrap_phase failed (%s); using NumPy axis unwrap fallback.", exc)
            unwrapped = _numpy_unwrap(work)
    else:
        LOG.warning("scikit-image unavailable; using NumPy axis unwrap fallback.")
        unwrapped = _numpy_unwrap(work)
    if mask is not None and np.any(mask):
        med = np.median(unwrapped[np.asarray(mask, dtype=bool)])
        unwrapped = unwrapped - med
    return finite_array(unwrapped)


def _numpy_unwrap(data: np.ndarray) -> np.ndarray:
    out = np.asarray(data, dtype=np.float64)
    for axis in range(out.ndim):
        out = np.unwrap(out, axis=axis)
    return out


def unwrap_phase_series(phase_rad: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    return np.stack([unwrap_echo_phase(phase_rad[..., i], mask) for i in range(phase_rad.shape[-1])], axis=-1)


def phase_quality_mask(phase_rad: np.ndarray) -> np.ndarray:
    amp = np.abs(np.mean(np.exp(1j * phase_rad), axis=-1))
    return amp > max(0.05, robust_percentile(amp, 20))
