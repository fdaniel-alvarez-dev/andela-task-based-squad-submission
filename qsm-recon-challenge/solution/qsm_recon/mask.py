from __future__ import annotations

import logging

import numpy as np

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover
    ndi = None

try:
    from skimage.filters import threshold_otsu
except Exception:  # pragma: no cover
    threshold_otsu = None

from .utils import finite_array, robust_percentile


LOG = logging.getLogger("qsm_recon")


def combined_magnitude(magnitude: np.ndarray) -> np.ndarray:
    mag = np.maximum(np.asarray(magnitude, dtype=np.float64), 0.0)
    return finite_array(np.sqrt(np.mean(mag * mag, axis=-1)))


def brain_mask(magnitude: np.ndarray) -> np.ndarray:
    rss = combined_magnitude(magnitude)
    finite = rss[np.isfinite(rss)]
    if finite.size == 0 or np.nanmax(finite) <= 0:
        return np.ones(rss.shape, dtype=bool)
    p2, p98 = np.percentile(finite, [2, 98])
    norm = np.clip((rss - p2) / max(p98 - p2, 1e-6), 0.0, 1.0)
    values = norm[norm > 0]
    if values.size and threshold_otsu is not None:
        try:
            threshold = float(threshold_otsu(values))
        except Exception:
            threshold = robust_percentile(norm, 55)
    else:
        threshold = robust_percentile(norm, 55)
    mask = norm > max(0.03, min(threshold * 0.75, 0.35))
    if ndi is None:
        LOG.warning("scipy unavailable; returning unrefined percentile mask.")
        return mask.astype(bool)
    structure = ndi.generate_binary_structure(3, 2)
    mask = ndi.binary_opening(mask, structure=structure, iterations=1)
    mask = ndi.binary_closing(mask, structure=structure, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    labels, nlab = ndi.label(mask)
    if nlab > 1:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        keep = int(np.argmax(counts))
        mask = labels == keep
    if mask.sum() < 0.01 * mask.size:
        mask = norm > robust_percentile(norm, 40)
    return mask.astype(bool)


def erode_mask(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    if iterations <= 0 or ndi is None:
        return np.asarray(mask, dtype=bool)
    return ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(3, 1), iterations=iterations)
