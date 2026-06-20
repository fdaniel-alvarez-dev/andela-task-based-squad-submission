from __future__ import annotations

import numpy as np


def dipole_kernel(shape: tuple[int, int, int], voxel_size: tuple[float, float, float] | np.ndarray, b0_dir=(0.0, 0.0, 1.0)) -> np.ndarray:
    voxel_size = np.asarray(voxel_size[:3], dtype=np.float64)
    b0 = np.asarray(b0_dir, dtype=np.float64)
    b0 = b0 / max(float(np.linalg.norm(b0)), 1e-12)
    grids = np.meshgrid(
        *[np.fft.fftfreq(n, d=float(v)) for n, v in zip(shape, voxel_size)],
        indexing="ij",
    )
    kx, ky, kz = grids
    k2 = kx * kx + ky * ky + kz * kz
    kdot = kx * b0[0] + ky * b0[1] + kz * b0[2]
    kernel = np.zeros(shape, dtype=np.float64)
    nz = k2 > 0
    kernel[nz] = 1.0 / 3.0 - (kdot[nz] * kdot[nz]) / k2[nz]
    kernel[0, 0, 0] = 0.0
    return kernel.astype(np.float32)


def forward_field(chi_ppm: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    field = np.fft.ifftn(np.fft.fftn(chi_ppm) * kernel).real
    return field.astype(np.float32)
