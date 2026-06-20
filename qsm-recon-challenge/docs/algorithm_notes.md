# Algorithm Notes

The solver implements a compact QSM pipeline that can run in a normal Python environment. It is not a wrapper around FSL, STI Suite, MEDI, or MATLAB code.

## Input Discovery

The loader searches the input `anat` directory recursively for NIfTI files. It accepts common BIDS-like magnitude and phase names, including `part-mag`, `part-phase`, `magnitude`, `phase`, `mag`, and `ph`. It supports either a 4D multi-echo file or separate 3D per-echo files.

Echo times come from JSON sidecars. Values greater than one are treated as milliseconds and converted to seconds. Echoes are sorted by TE before reconstruction.

## Phase Handling

Phase is normalized to radians. Data already in roughly `[-pi, pi]` is left alone. Integer-scaled phase, for example data near `[-4096, 4096]`, is scaled into radians using the observed range. Unusual ranges are wrapped through the complex angle as a conservative last resort.

The preferred unwrapping method is `skimage.restoration.unwrap_phase`. If that is not available, the code falls back to deterministic NumPy unwrapping along each axis. The fallback is less capable, but it still produces finite data and a clear warning.

## Mask and Field Fit

The brain mask is built from root-mean-square magnitude. The code applies robust intensity normalization, Otsu thresholding when available, binary morphology, hole filling, and largest-component selection.

The field map is estimated with voxelwise magnitude-weighted least squares:

- independent variable: TE in seconds
- dependent variable: unwrapped phase in radians
- slope: radians per second
- frequency: `slope / (2*pi)` Hz
- field shift: `frequency / (gamma * B0) * 1e6` ppm

The challenge constants are `B0 = 7.0 T` and `gamma = 42.57747892e6 Hz/T`.

## Background Removal

The background removal is an SMV-style approximation. It subtracts spherical local means at decreasing radii and then removes a low-order polynomial trend inside the mask. This is lighter than a full V-SHARP or RESHARP implementation, but it handles boundary sensitivity better than plain whole-brain detrending. If convolution or morphology fails, the polynomial detrending path still returns a finite local field.

## Dipole Inversion

The solver builds a k-space dipole kernel from matrix size, voxel size, and B0 direction. The default B0 direction is `[0, 0, 1]`.

Two inversion modes are implemented:

- thresholded k-space division
- regularized Tikhonov inversion

The default path uses Tikhonov inversion, blends in a small amount of thresholded inversion, and applies magnitude-edge-aware smoothing. The goal is to reduce streaking without flattening tissue contrast.

## Calcification Handling

The challenge states that the data contains a calcification. The solver does not hard-code any label or location. It builds a preliminary susceptibility map, detects robust high-magnitude outliers inside the mask, and downweights their influence in the second inversion pass. This is deliberately conservative: it tries to reduce long-range streaks while preserving the high-susceptibility or diamagnetic moment as much as possible.

## Referencing

The final map is referenced to a stable in-mask median, preferably using a mid-intensity magnitude band. Outside-mask voxels are set to zero. The saved data are finite `float32` ppm values with the input affine and compatible NIfTI header.
