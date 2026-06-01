"""Installed example entry points."""

from __future__ import annotations

import argparse

import numpy as np

from eth_toolkit.numerics import density_of_states_counts, is_hermitian
from eth_toolkit.spin import dense_spectrum, heisenberg_nnn_hamiltonian


def tiny_heisenberg_main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a tiny Heisenberg-chain calculation without generated paper data."
    )
    parser.add_argument("--nqubits", type=int, default=4, help="Small chain size for a quick laptop run")
    parser.add_argument("--delta", type=float, default=1.0, help="Heisenberg anisotropy")
    parser.add_argument("--random-frac", type=float, default=0.0, help="Strengthen the first bond by this fraction")
    parser.add_argument("--dos-window", type=float, default=0.5, help="Window used for the simple DOS count")
    args = parser.parse_args()

    hamiltonian = heisenberg_nnn_hamiltonian(
        args.nqubits,
        delta=args.delta,
        random_frac=args.random_frac,
    )
    energies = dense_spectrum(hamiltonian)
    dos_counts = density_of_states_counts(energies, args.dos_window)

    print(f"nqubits: {args.nqubits}")
    print(f"dimension: {hamiltonian.shape[0]}")
    print(f"hermitian: {is_hermitian(hamiltonian)}")
    print(f"lowest energy: {np.min(energies):.8g}")
    print(f"highest energy: {np.max(energies):.8g}")
    print(f"max DOS count in window {args.dos_window}: {int(np.max(dos_counts))}")

__all__ = ["tiny_heisenberg_main"]
