#!/usr/bin/env bash
set -euo pipefail

INPUT_DIR="${QSM_INPUT_DIR:-/app/data/sub-1/anat}"
OUTPUT="${QSM_OUTPUT:-/app/data/derivatives/qsm/sub-1/anat/sub-1_MEGRE_Chimap.nii}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd):${PYTHONPATH:-}"

echo "[qsm] input: ${INPUT_DIR}"
echo "[qsm] output: ${OUTPUT}"

if [[ ! -d "${INPUT_DIR}" ]]; then
  echo "[qsm] ERROR: input directory does not exist: ${INPUT_DIR}" >&2
  exit 2
fi

mkdir -p "$(dirname "${OUTPUT}")"
"${PYTHON_BIN}" -m qsm_recon.cli --input-dir "${INPUT_DIR}" --output "${OUTPUT}"
echo "[qsm] done"
