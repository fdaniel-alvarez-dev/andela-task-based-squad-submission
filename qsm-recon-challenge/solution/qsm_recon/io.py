from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import nibabel as nib
except Exception as exc:  # pragma: no cover - exercised in missing dependency environments
    nib = None
    _NIB_ERROR = exc
else:
    _NIB_ERROR = None

from .utils import ensure_parent, finite_array


LOG = logging.getLogger("qsm_recon")
DEFAULT_TES = np.array([0.004, 0.012, 0.020, 0.028], dtype=float)


@dataclass(frozen=True)
class EchoSeries:
    magnitude: np.ndarray
    phase: np.ndarray
    tes: np.ndarray
    affine: np.ndarray
    header: object
    reference_path: Path
    warnings: tuple[str, ...] = ()


def _need_nibabel() -> None:
    if nib is None:
        raise RuntimeError(
            "nibabel is required for NIfTI I/O. Install dependencies with `pip install -r requirements.txt`."
        ) from _NIB_ERROR


def json_sidecar(path: Path) -> Path:
    name = path.name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return path.with_name(name[: -len(suffix)] + ".json")
    return path.with_suffix(".json")


def read_json(path: Path) -> dict:
    sidecar = json_sidecar(path)
    if not sidecar.exists():
        return {}
    with sidecar.open("r", encoding="utf-8") as f:
        return json.load(f)


def _echo_from_name(path: Path) -> int | None:
    match = re.search(r"(?:echo-|e)(\d+)", path.name, flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _normalize_te_value(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    try:
        te = float(value)
    except (TypeError, ValueError):
        return None
    if te <= 0:
        return None
    if te > 1.0:
        te /= 1000.0
    return te


def echo_times_from_metadata(paths: Iterable[Path], n_echoes: int) -> tuple[np.ndarray, list[str]]:
    warnings: list[str] = []
    paths = list(paths)
    collected: list[tuple[int, float]] = []
    list_te: list[float] | None = None
    for i, path in enumerate(paths):
        meta = read_json(path)
        value = meta.get("EchoTime", meta.get("EchoTime1"))
        if isinstance(value, list):
            vals = [_normalize_te_value(v) for v in value]
            vals = [v for v in vals if v is not None]
            if len(vals) >= n_echoes:
                list_te = vals[:n_echoes]
        te = _normalize_te_value(value)
        if te is not None:
            echo_index = _echo_from_name(path) or (i + 1)
            collected.append((echo_index, te))
    if list_te is not None:
        return np.asarray(list_te, dtype=float), warnings
    if len(collected) >= n_echoes:
        collected.sort(key=lambda item: item[0])
        return np.asarray([te for _, te in collected[:n_echoes]], dtype=float), warnings
    if n_echoes <= len(DEFAULT_TES):
        warnings.append(f"EchoTime metadata incomplete; using fallback TE values {DEFAULT_TES[:n_echoes].tolist()} seconds.")
        return DEFAULT_TES[:n_echoes].copy(), warnings
    base = DEFAULT_TES[-1] + 0.008 * np.arange(1, n_echoes - len(DEFAULT_TES) + 1)
    fallback = np.concatenate([DEFAULT_TES, base])
    warnings.append(f"EchoTime metadata incomplete; extended fallback TE values to {fallback.tolist()} seconds.")
    return fallback, warnings


def _is_nifti(path: Path) -> bool:
    return path.name.endswith(".nii") or path.name.endswith(".nii.gz")


def _classify(path: Path) -> str | None:
    name = path.name.lower()
    if any(token in name for token in ("phase", "part-phase", "_ph", "phasediff")):
        return "phase"
    if any(token in name for token in ("magnitude", "part-mag", "_mag", "mag_")):
        return "magnitude"
    return None


def _load_stack(paths: list[Path]) -> tuple[np.ndarray, object, np.ndarray, Path]:
    _need_nibabel()
    if not paths:
        raise FileNotFoundError("No NIfTI files found for requested image type.")
    images = [nib.load(str(path)) for path in paths]
    first = images[0]
    data = [np.asanyarray(img.dataobj, dtype=np.float32) for img in images]
    if len(data) == 1 and data[0].ndim == 4:
        arr = data[0]
    elif len(data) == 1 and data[0].ndim == 3:
        arr = data[0][..., None]
    else:
        arr = np.stack([np.squeeze(d) for d in data], axis=-1)
    if arr.ndim != 4:
        raise ValueError(f"Expected 3D per-echo or 4D multi-echo data, got {arr.shape} from {paths[0]}")
    return finite_array(arr), first.header.copy(), np.array(first.affine), paths[0]


def discover_bids(input_dir: str | Path) -> EchoSeries:
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    files = sorted(path for path in input_dir.rglob("*") if path.is_file() and _is_nifti(path))
    mag_paths = [path for path in files if _classify(path) == "magnitude"]
    phase_paths = [path for path in files if _classify(path) == "phase"]
    if not mag_paths or not phase_paths:
        raise FileNotFoundError(
            f"Could not find both magnitude and phase NIfTI files under {input_dir}. "
            "Expected BIDS-like names containing magnitude/mag/part-mag and phase/ph/part-phase."
        )
    magnitude, header, affine, ref = _load_stack(mag_paths)
    phase, _, _, phase_ref = _load_stack(phase_paths)
    if magnitude.shape[:3] != phase.shape[:3]:
        raise ValueError(f"Magnitude and phase matrix sizes differ: {magnitude.shape} vs {phase.shape}")
    n_echoes = min(magnitude.shape[-1], phase.shape[-1])
    magnitude = magnitude[..., :n_echoes]
    phase = phase[..., :n_echoes]
    te_paths = phase_paths or mag_paths
    tes, warnings = echo_times_from_metadata(te_paths, n_echoes)
    order = np.argsort(tes)
    tes = tes[order]
    magnitude = magnitude[..., order]
    phase = phase[..., order]
    for msg in warnings:
        LOG.warning(msg)
    LOG.info("Loaded %d echoes from %s and %s", n_echoes, ref.name, phase_ref.name)
    return EchoSeries(magnitude=magnitude, phase=phase, tes=tes, affine=affine, header=header, reference_path=ref, warnings=tuple(warnings))


def save_nifti(data: np.ndarray, output: str | Path, affine: np.ndarray, header: object | None = None) -> None:
    _need_nibabel()
    output = ensure_parent(output)
    hdr = header.copy() if header is not None else None
    arr = finite_array(data, dtype=np.float32)
    img = nib.Nifti1Image(arr, affine, header=hdr)
    img.set_data_dtype(np.float32)
    nib.save(img, str(output))
