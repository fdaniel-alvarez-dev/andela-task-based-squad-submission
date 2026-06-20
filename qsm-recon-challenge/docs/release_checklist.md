# Release Checklist

Before submission:

- Run `python3 -m pytest -q`.
- Run `bash scripts/smoke_test.sh`.
- On real challenge data, run `bash solution/solve.sh`.
- Validate the real output with `python3 scripts/validate_outputs.py --output /app/data/derivatives/qsm/sub-1/anat/sub-1_MEGRE_Chimap.nii`.
- Confirm that `.input`, `.git`, caches, and machine-local absolute paths are absent from the submitted tree.

Known limits:

- Hidden ground truth is unavailable, so no hidden metric can be honestly reported here.
- The background-removal step is an SMV-style approximation with a polynomial fallback, not a full production V-SHARP implementation.
- Phase unwrapping quality depends on the installed `scikit-image`; the NumPy fallback is deterministic but less sophisticated.
