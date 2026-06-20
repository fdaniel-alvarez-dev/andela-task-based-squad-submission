from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest


pytest.importorskip("nibabel")


def write_nifti(path: Path, data: np.ndarray, voxel=(1.0, 1.0, 1.0), meta: dict | None = None) -> None:
    import nibabel as nib

    affine = np.diag([*voxel, 1.0])
    nib.save(nib.Nifti1Image(data.astype(np.float32), affine), str(path))
    if meta is not None:
        suffix = ".nii.gz" if path.name.endswith(".nii.gz") else ".nii"
        path.with_name(path.name[: -len(suffix)] + ".json").write_text(json.dumps(meta), encoding="utf-8")
