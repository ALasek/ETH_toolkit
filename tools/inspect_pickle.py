#!/usr/bin/env python3
"""Summarize the contents of a pickle file without hand-editing analysis code."""

from __future__ import annotations

import argparse
import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    from scipy import sparse as sp
except ImportError:  # pragma: no cover
    sp = None


def summarize(value: Any, indent: int = 0, max_items: int = 5) -> list[str]:
    prefix = " " * indent
    lines: list[str] = []

    if np is not None and isinstance(value, np.ndarray):
        line = f"{prefix}ndarray shape={value.shape} dtype={value.dtype}"
        if value.size and np.issubdtype(value.dtype, np.number):
            finite = value[np.isfinite(value)] if np.issubdtype(value.dtype, np.floating) else value.reshape(-1)
            if finite.size:
                line += f" min={np.min(finite)!r} max={np.max(finite)!r}"
        lines.append(line)
        return lines

    if sp is not None and sp.issparse(value):
        lines.append(
            f"{prefix}{type(value).__name__} shape={value.shape} dtype={value.dtype} nnz={value.nnz}"
        )
        return lines

    if isinstance(value, Mapping):
        lines.append(f"{prefix}{type(value).__name__} len={len(value)}")
        for index, (key, item) in enumerate(value.items()):
            if index >= max_items:
                lines.append(f"{prefix}  ...")
                break
            lines.append(f"{prefix}  key={key!r}")
            lines.extend(summarize(item, indent + 4, max_items=max_items))
        return lines

    if isinstance(value, (str, bytes)):
        preview = value if len(value) <= 80 else value[:77] + "..."
        lines.append(f"{prefix}{type(value).__name__} value={preview!r}")
        return lines

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        lines.append(f"{prefix}{type(value).__name__} len={len(value)}")
        for index, item in enumerate(value[:max_items]):
            lines.append(f"{prefix}  [{index}]")
            lines.extend(summarize(item, indent + 4, max_items=max_items))
        if len(value) > max_items:
            lines.append(f"{prefix}  ...")
        return lines

    if hasattr(value, "shape") and hasattr(value, "dtype"):
        lines.append(f"{prefix}{type(value).__name__} shape={value.shape} dtype={value.dtype}")
        return lines

    if hasattr(value, "__dict__") and not isinstance(value, type):
        attrs = sorted(value.__dict__.keys())
        preview = ", ".join(attrs[:max_items])
        suffix = ", ..." if len(attrs) > max_items else ""
        lines.append(f"{prefix}{type(value).__name__} attrs=[{preview}{suffix}]")
        return lines

    lines.append(f"{prefix}{type(value).__name__} value={value!r}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Path to a .pickle file")
    args = parser.parse_args()

    try:
        with args.path.open("rb") as handle:
            value = pickle.load(handle)
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Could not import dependency {exc.name!r} needed to unpickle {args.path}. "
            "Install the packages from requirements.txt and retry."
        ) from exc

    print(f"path: {args.path}")
    for line in summarize(value):
        print(line)


if __name__ == "__main__":
    main()
