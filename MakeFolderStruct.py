"""Create the directory structure expected by the Heisenberg workflows."""

from __future__ import annotations

from pathlib import Path

from eth_toolkit.paths import build_required_directories


def main() -> None:
    root = Path(__file__).resolve().parent
    for path in build_required_directories(root):
        path.mkdir(parents=True, exist_ok=True)
        print(f"ensured: {path.relative_to(root)}")


if __name__ == "__main__":
    main()
