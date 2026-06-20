#!/usr/bin/env bash
set -euo pipefail

TMPDIR="$(mktemp -d)"
trap 'rm -rf "${TMPDIR}"' EXIT

INPUT_DIR="${TMPDIR}/data/sub-1/anat"
OUTPUT="${TMPDIR}/data/derivatives/qsm/sub-1/anat/sub-1_MEGRE_Chimap.nii"
mkdir -p "${INPUT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/solution:${PYTHONPATH:-}"

"${PYTHON_BIN}" - <<'PY' "${INPUT_DIR}"
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib

from qsm_recon.dipole import dipole_kernel, forward_field

out = Path(sys.argv[1])
shape = (18, 18, 14)
voxel = (1.0, 1.0, 1.2)
tes = np.array([0.004, 0.012, 0.020, 0.028])
grid = np.indices(shape).astype(float)
center = np.array(shape)[:, None, None, None] / 2
r2 = np.sum(((grid - center) / np.array([5.0, 5.0, 4.0])[:, None, None, None]) ** 2, axis=0)
mask = r2 < 1.0
chi = np.zeros(shape, dtype=np.float32)
chi[mask] = 0.04
chi[7:10, 7:10, 6:8] = -0.22
field = forward_field(chi, dipole_kernel(shape, voxel))
gamma = 42.57747892e6
b0 = 7.0
slope = field / 1e6 * gamma * b0 * 2 * np.pi
phase = np.stack([np.angle(np.exp(1j * slope * te)) for te in tes], axis=-1).astype(np.float32)
mag0 = (1000 * mask + 50).astype(np.float32)
mag = np.stack([mag0 * np.exp(-te / 0.04) for te in tes], axis=-1).astype(np.float32)
affine = np.diag([*voxel, 1.0])
nib.save(nib.Nifti1Image(mag, affine), out / "sub-1_echo-all_part-mag_MEGRE.nii")
nib.save(nib.Nifti1Image(phase, affine), out / "sub-1_echo-all_part-phase_MEGRE.nii")
(out / "sub-1_echo-all_part-phase_MEGRE.json").write_text(json.dumps({"EchoTime": tes.tolist()}), encoding="utf-8")
PY

QSM_INPUT_DIR="${INPUT_DIR}" QSM_OUTPUT="${OUTPUT}" bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/solution/solve.sh"
"${PYTHON_BIN}" "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/validate_outputs.py" --output "${OUTPUT}" --allow-nonstandard-path
