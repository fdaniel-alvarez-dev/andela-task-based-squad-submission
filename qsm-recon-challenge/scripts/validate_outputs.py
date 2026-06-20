#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


REQUIRED_OUTPUT = Path("/app/data/derivatives/qsm/sub-1/anat/sub-1_MEGRE_Chimap.nii")


def validate_output(path: Path, strict_path: bool = True) -> None:
    try:
        import nibabel as nib
    except Exception as exc:
        raise SystemExit("nibabel is required to validate NIfTI outputs. Install requirements.txt.") from exc
    if strict_path and path != REQUIRED_OUTPUT:
        raise SystemExit(f"Output path does not match required contract: {path} != {REQUIRED_OUTPUT}")
    if not path.exists():
        raise SystemExit(f"Output file does not exist: {path}")
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if data.ndim != 3:
        raise SystemExit(f"Expected a 3D Chi map, got shape {data.shape}")
    if not np.all(np.isfinite(data)):
        raise SystemExit("Output contains NaN or Inf values.")
    zooms = img.header.get_zooms()[:3]
    if len(zooms) != 3 or any(float(z) <= 0 for z in zooms):
        raise SystemExit(f"Invalid voxel sizes in header: {zooms}")
    if not np.all(np.isfinite(img.affine)):
        raise SystemExit("Affine contains non-finite values.")
    max_abs = float(np.max(np.abs(data))) if data.size else 0.0
    if max_abs > 20.0:
        raise SystemExit(f"Chi values look implausible for ppm QSM: max abs {max_abs:.3g}")
    print(f"OK: {path} shape={data.shape} dtype={data.dtype} max_abs_ppm={max_abs:.4g}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the required QSM output contract.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-nonstandard-path", action="store_true")
    args = parser.parse_args()
    validate_output(args.output, strict_path=not args.allow_nonstandard_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
