from __future__ import annotations

import logging

import numpy as np

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover
    ndi = None

from .utils import finite_array


LOG = logging.getLogger("qsm_recon")


def _poly_design(coords: np.ndarray) -> np.ndarray:
    x, y, z = coords
    return np.column_stack(
        [
            np.ones_like(x),
            x,
            y,
            z,
            x * x,
            y * y,
            z * z,
            x * y,
            x * z,
            y * z,
        ]
    )


def polynomial_detrend(field_ppm: np.ndarray, mask: np.ndarray, order: int = 2) -> np.ndarray:
    field = np.asarray(field_ppm, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() < 20:
        return finite_array(np.where(mask, field - np.median(field[mask]) if mask.any() else field, 0.0))
    idx = np.where(mask)
    shape = np.asarray(field.shape, dtype=np.float64)
    coords = np.vstack([(idx[i] - (shape[i] - 1) / 2.0) / max(shape[i], 1.0) for i in range(3)])
    X = _poly_design(coords) if order >= 2 else np.column_stack([np.ones(coords.shape[1]), coords.T])
    y = field[idx]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    full_idx = np.indices(field.shape, dtype=np.float64)
    full_coords = np.vstack([(full_idx[i].ravel() - (shape[i] - 1) / 2.0) / max(shape[i], 1.0) for i in range(3)])
    Xfull = _poly_design(full_coords) if order >= 2 else np.column_stack([np.ones(full_coords.shape[1]), full_coords.T])
    trend = (Xfull @ coef).reshape(field.shape)
    local = field - trend
    local[~mask] = 0.0
    return finite_array(local)


def _spherical_kernel(radius_vox: int) -> np.ndarray:
    ax = np.arange(-radius_vox, radius_vox + 1)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    sphere = (xx * xx + yy * yy + zz * zz) <= radius_vox * radius_vox
    kernel = sphere.astype(np.float64)
    kernel /= kernel.sum()
    return kernel


def remove_background(field_ppm: np.ndarray, mask: np.ndarray, voxel_size: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    field = np.asarray(field_ppm, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if ndi is None:
        LOG.warning("scipy unavailable; using polynomial background detrending only.")
        return polynomial_detrend(field, mask), mask
    try:
        local = field.copy()
        work_mask = mask.copy()
        min_vox = max(float(np.min(voxel_size)), 1e-6)
        radii = [max(1, int(round(mm / min_vox))) for mm in (6.0, 4.0, 2.0)]
        for radius in radii:
            kernel = _spherical_kernel(radius)
            smv_field = ndi.convolve(local * work_mask, kernel, mode="constant", cval=0.0)
            smv_mask = ndi.convolve(work_mask.astype(float), kernel, mode="constant", cval=0.0)
            valid = work_mask & (smv_mask > 0.98)
            corrected = local - smv_field / np.maximum(smv_mask, 1e-6)
            local[valid] = corrected[valid]
            work_mask = ndi.binary_erosion(work_mask, iterations=1)
            if work_mask.sum() < 50:
                work_mask = valid
                break
        if work_mask.sum() < 20:
            work_mask = mask
        local = polynomial_detrend(local, work_mask)
        if work_mask.sum() < mask.sum():
            fill = ndi.distance_transform_edt(~work_mask, return_distances=False, return_indices=True)
            local = local[tuple(fill)]
            local[~mask] = 0.0
        return finite_array(local), mask
    except Exception as exc:
        LOG.warning("SMV background removal failed (%s); using polynomial detrending fallback.", exc)
        return polynomial_detrend(field, mask), mask
