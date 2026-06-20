# Validation Notes

The tests prove contracts that can be checked without the hidden ground truth:

- echo-time parsing handles seconds, milliseconds, sorting, and fallback warnings
- phase normalization preserves radian data and scales integer-like data
- weighted phase fitting recovers a synthetic frequency and downweights a bad low-magnitude echo
- the dipole kernel has the right shape, finite values, a handled singularity, and voxel-size sensitivity
- a synthetic susceptibility phantom can be forward-modeled and reconstructed with meaningful correlation
- the end-to-end solver writes a finite NIfTI file with matching shape and affine
- the submitted tree contains source, tests, docs, scripts, and no temporary input/cache directories

These tests do not prove the hidden challenge metrics. They cannot measure NRMSE, deep-gray-matter slope error, blood error, or calcification moment error because the evaluator masks and ground truth are private.

`scripts/smoke_test.sh` creates a tiny synthetic MEGRE-like dataset in a temporary directory, runs `bash solution/solve.sh`, and validates the resulting NIfTI. Passing the smoke test means the package can perform the whole reconstruction workflow, not that it has passed the hidden scoring system.

Output checklist:

- path is exactly `/app/data/derivatives/qsm/sub-1/anat/sub-1_MEGRE_Chimap.nii` for the real run
- file is loadable by nibabel
- data are 3D
- data are finite
- affine and voxel sizes are valid
- values are plausible ppm-scale susceptibility values
