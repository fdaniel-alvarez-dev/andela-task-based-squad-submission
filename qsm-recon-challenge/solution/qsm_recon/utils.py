from __future__ import annotations

import logging
from pathlib import Path

import numpy as np


LOGGER = logging.getLogger("qsm_recon")


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="[qsm] %(levelname)s: %(message)s")


def finite_array(data: np.ndarray, fill: float = 0.0, dtype=np.float32) -> np.ndarray:
    out = np.asarray(data, dtype=np.float64)
    out = np.nan_to_num(out, nan=fill, posinf=fill, neginf=fill)
    return out.astype(dtype, copy=False)


def robust_percentile(data: np.ndarray, q: float, mask: np.ndarray | None = None) -> float:
    values = np.asarray(data)
    if mask is not None:
        values = values[np.asarray(mask, dtype=bool)]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, q))


def robust_scale(data: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    values = np.asarray(data)
    if mask is not None:
        values = values[np.asarray(mask, dtype=bool)]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    scale = 1.4826 * mad
    if scale <= 1e-12:
        p16, p84 = np.percentile(values, [16, 84])
        scale = max(float((p84 - p16) / 2.0), 1e-6)
    return med, scale


def ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def require_3d(name: str, arr: np.ndarray) -> None:
    if np.asarray(arr).ndim != 3:
        raise ValueError(f"{name} must be 3D, got shape {np.asarray(arr).shape}")
