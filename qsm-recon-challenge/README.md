# qsm-recon-challenge

This repository contains a pure-Python Quantitative Susceptibility Mapping solver. It reconstructs a Chi map in ppm from multi-echo magnitude and phase MRI data, with defaults aimed at a 7T, four-echo MEGRE simulation.

The required run command is:

```bash
bash solution/solve.sh
```

By default it reads:

```text
/app/data/sub-1/anat
```

and writes the required output:

```text
/app/data/derivatives/qsm/sub-1/anat/sub-1_MEGRE_Chimap.nii
```

The same solver can be called directly:

```bash
PYTHONPATH=solution python3 -m qsm_recon.cli \
  --input-dir /app/data/sub-1/anat \
  --output /app/data/derivatives/qsm/sub-1/anat/sub-1_MEGRE_Chimap.nii
```

## Dependencies

The solver uses common scientific Python packages: `numpy`, `scipy`, `nibabel`, and `scikit-image`. `pytest` is used for tests.

```bash
python3 -m pip install -r requirements.txt
```

No GPU, MATLAB, FSL, STI Suite, MEDI toolbox, cloud service, credentials, or external neuroimaging binary is required.

## Algorithm

The pipeline is deterministic and follows the usual QSM stages:

1. Discover BIDS-like magnitude and phase NIfTI files under the input `anat` directory.
2. Parse echo times from JSON sidecars, accepting seconds or milliseconds. If metadata is incomplete, it falls back to 4, 12, 20, and 28 ms and logs that decision.
3. Normalize phase to radians, including common integer-scaled encodings.
4. Build a brain mask from root-mean-square magnitude with thresholding and morphology.
5. Unwrap phase echo-by-echo.
6. Fit phase versus echo time using magnitude-weighted least squares.
7. Convert fitted phase slope to field shift in ppm using 7T and `gamma = 42.57747892e6 Hz/T`.
8. Remove background field with an SMV-style approximation and polynomial detrending fallback.
9. Run regularized dipole inversion with a magnitude-edge-aware smoothing step and conservative calcification outlier weighting.
10. Reference the final susceptibility to an in-mask tissue-like median, clip only extreme outliers, and save finite `float32` NIfTI data.

The implementation is practical rather than a claim of clinical-grade QSM. It is built to produce a stable challenge submission without access to the hidden ground truth.

## Tests and Validation

Run:

```bash
python3 -m pytest -q
bash scripts/smoke_test.sh
```

The validation script checks the final contract:

```bash
python3 scripts/validate_outputs.py \
  --output /app/data/derivatives/qsm/sub-1/anat/sub-1_MEGRE_Chimap.nii
```

For temporary smoke-test outputs, pass `--allow-nonstandard-path`.

## Troubleshooting

If the solver reports missing inputs, check that magnitude and phase files have BIDS-like names containing `magnitude`, `mag`, `part-mag`, `phase`, `ph`, or `part-phase`.

If `nibabel` import fails, install `requirements.txt` in the target environment. The solver intentionally fails early for missing NIfTI support because silently writing a non-NIfTI file would break the submission contract.

If echo-time metadata is absent, the solver uses the challenge echo times. That fallback is logged and documented because it is an assumption, not discovered evidence.

One filesystem note: on some mounted Windows/WSL folders, `chmod +x` may fail even when the script is usable through `bash solution/solve.sh`.
