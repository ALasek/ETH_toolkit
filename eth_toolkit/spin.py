"""Small-system spin-chain operators for examples and smoke tests."""

from __future__ import annotations

import numpy as np
from scipy import sparse as sp


def pauli_matrices(dtype: np.dtype = np.complex128) -> dict[str, sp.csr_matrix]:
    return {
        "x": sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=dtype)),
        "y": sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=dtype)),
        "z": sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=dtype)),
        "i": sp.identity(2, dtype=dtype, format="csr"),
    }


def operator_on_sites(
    operators: dict[int, sp.spmatrix],
    nqubits: int,
    *,
    dtype: np.dtype = np.complex128,
) -> sp.csr_matrix:
    if nqubits < 1:
        raise ValueError("nqubits must be positive")
    if any(site < 0 or site >= nqubits for site in operators):
        raise ValueError("operator site index out of range")

    matrices = pauli_matrices(dtype)
    result = sp.csr_matrix([[1]], dtype=dtype)
    for site in range(nqubits):
        factor = operators.get(site, matrices["i"])
        result = sp.kron(result, factor, format="csr")
    return result


def two_site_operator(
    sigma_a: sp.spmatrix,
    sigma_b: sp.spmatrix,
    site_a: int,
    site_b: int,
    nqubits: int,
) -> sp.csr_matrix:
    if site_a == site_b:
        raise ValueError("site_a and site_b must be different")
    return operator_on_sites({site_a: sigma_a, site_b: sigma_b}, nqubits)


def heisenberg_nnn_hamiltonian(
    nqubits: int,
    *,
    j: float = 1.0,
    delta: float = 1.0,
    nnn_ratio: float = 0.5,
    random_frac: float = 0.0,
) -> sp.csr_matrix:
    if nqubits < 2:
        raise ValueError("nqubits must be at least 2")

    matrices = pauli_matrices()
    hamiltonian = sp.csr_matrix((2**nqubits, 2**nqubits), dtype=np.complex128)

    def add_pair(site_a: int, site_b: int, coefficient: float) -> None:
        nonlocal hamiltonian
        term = (
            delta * two_site_operator(matrices["z"], matrices["z"], site_a, site_b, nqubits)
            + two_site_operator(matrices["x"], matrices["x"], site_a, site_b, nqubits)
            + two_site_operator(matrices["y"], matrices["y"], site_a, site_b, nqubits)
        )
        hamiltonian = hamiltonian + coefficient * term

    for site in range(nqubits - 1):
        bond_factor = 1.0 + random_frac if site == 0 else 1.0
        add_pair(site, site + 1, j * bond_factor)

    for site in range(nqubits - 2):
        bond_factor = 1.0 + random_frac if site == 0 else 1.0
        add_pair(site, site + 2, j * nnn_ratio * bond_factor)

    return hamiltonian.tocsr()


def dense_spectrum(matrix: sp.spmatrix) -> np.ndarray:
    return np.linalg.eigvalsh(matrix.toarray())
