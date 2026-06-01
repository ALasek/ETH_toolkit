from __future__ import annotations

import numpy as np

from eth_toolkit.numerics import density_of_states_counts, find_nearest, is_hermitian


def test_find_nearest_returns_value_and_index() -> None:
    value, index = find_nearest(np.array([-1.0, 0.25, 2.0]), 0.2)
    assert value == 0.25
    assert index == 1


def test_density_of_states_counts_uses_centered_window() -> None:
    counts = density_of_states_counts(np.array([0.0, 0.1, 1.0]), window=0.25)
    assert counts.tolist() == [2, 2, 1]


def test_is_hermitian_detects_nonhermitian_matrix() -> None:
    assert is_hermitian(np.array([[1, 1j], [-1j, 2]]))
    assert not is_hermitian(np.array([[1, 1], [0, 1]]))
