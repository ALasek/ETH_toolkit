from __future__ import annotations

from pathlib import Path

from eth_toolkit.paths import build_required_directories


def test_build_required_directories_includes_core_outputs() -> None:
    root = Path("repo")
    directories = set(build_required_directories(root))
    assert root / "statesSM" in directories
    assert root / "statesSMparts" in directories
    assert root / "Heisenberg" / "pickles" in directories
    assert root / "Heisenberg" / "Heis_ObsT10mid" / "pickles" in directories
