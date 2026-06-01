from __future__ import annotations

import numpy as np

from eth_toolkit.numerics import is_hermitian
from eth_toolkit.spin import dense_spectrum, heisenberg_nnn_hamiltonian


def test_tiny_heisenberg_hamiltonian_is_hermitian() -> None:
    hamiltonian = heisenberg_nnn_hamiltonian(4)
    assert hamiltonian.shape == (16, 16)
    assert is_hermitian(hamiltonian)


def test_tiny_heisenberg_spectrum_is_real_and_complete() -> None:
    spectrum = dense_spectrum(heisenberg_nnn_hamiltonian(3))
    assert spectrum.shape == (8,)
    assert np.all(np.isfinite(spectrum))
    assert np.allclose(spectrum, np.sort(spectrum))
