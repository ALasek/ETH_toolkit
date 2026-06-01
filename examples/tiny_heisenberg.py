#!/usr/bin/env python3
"""Run a tiny Heisenberg-chain calculation without generated paper data."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eth_toolkit.examples import tiny_heisenberg_main


if __name__ == "__main__":
    tiny_heisenberg_main()
