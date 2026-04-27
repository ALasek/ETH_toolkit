"""Create the directory structure expected by the Heisenberg workflows."""

from __future__ import annotations

from pathlib import Path


OBSERVABLE_SUFFIXES = ["00", "10", "11", "1m1", "20", "21", "22", "2m2", "2m1"]


def build_required_directories(root: Path) -> list[Path]:
    required = [
        root / "statesSM",
        root / "statesSMparts",
        root / "Heisenberg",
        root / "Heisenberg" / "pickles",
        root / "Heisenberg" / "images",
        root / "Heisenberg" / "logs",
    ]

    for suffix in OBSERVABLE_SUFFIXES:
        observable_dir = root / "Heisenberg" / f"Heis_ObsT{suffix}mid"
        required.append(observable_dir)
        required.append(observable_dir / "pickles")

    return required


def main() -> None:
    root = Path(__file__).resolve().parent
    for path in build_required_directories(root):
        path.mkdir(parents=True, exist_ok=True)
        print(f"ensured: {path.relative_to(root)}")


if __name__ == "__main__":
    main()
