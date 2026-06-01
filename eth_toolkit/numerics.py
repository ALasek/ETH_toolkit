"""Numerical helper functions used across lightweight tooling."""

from __future__ import annotations

import numpy as np
from scipy import sparse as sp


def find_nearest(values: np.ndarray, target: float) -> tuple[float, int]:
    array = np.asarray(values)
    index = int(np.abs(array - target).argmin())
    return float(array[index]), index


def density_of_states_counts(energies: np.ndarray, window: float) -> np.ndarray:
    energy_array = np.asarray(energies, dtype=float)
    counts = np.zeros(energy_array.shape, dtype=int)
    half_window = window / 2
    for index, energy in enumerate(energy_array):
        counts[index] = int(np.count_nonzero(np.abs(energy_array - energy) <= half_window))
    return counts


def is_hermitian(matrix: np.ndarray | sp.spmatrix, *, atol: float = 1e-10) -> bool:
    if sp.issparse(matrix):
        diff = matrix - matrix.getH()
        return diff.nnz == 0 or bool(np.allclose(diff.data, 0, atol=atol))
    return bool(np.allclose(matrix, np.conjugate(np.asarray(matrix).T), atol=atol))


def linear_model(x: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return slope * np.asarray(x, dtype=float) + intercept
