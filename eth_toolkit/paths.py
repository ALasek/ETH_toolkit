"""Repository path conventions for generated ETH_toolkit outputs."""

from __future__ import annotations

from pathlib import Path


OBSERVABLE_SUFFIXES = ["00", "10", "11", "1m1", "20", "21", "22", "2m2", "2m1"]


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_required_directories(root: Path) -> list[Path]:
    heisenberg = root / "Heisenberg"
    required = [
        root / "statesSM",
        root / "statesSMparts",
        heisenberg,
        heisenberg / "pickles",
        heisenberg / "images",
        heisenberg / "logs",
        heisenberg / "FDT",
        heisenberg / "FDT_MATLAB",
        heisenberg / "FDT_plots",
    ]

    for suffix in OBSERVABLE_SUFFIXES:
        observable_dir = heisenberg / f"Heis_ObsT{suffix}mid"
        required.append(observable_dir)
        required.append(observable_dir / "pickles")

    return required
