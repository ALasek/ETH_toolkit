#!/usr/bin/env python3
"""Generate a lightweight inventory of repository contents."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path


ARCHIVE_MARKERS = {"old code", "logs", "images", "__pycache__"}


def format_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--top", type=int, default=15, help="Number of largest files to print")
    parser.add_argument("--markdown", action="store_true", help="Print tables in markdown")
    args = parser.parse_args()

    root = args.root.resolve()
    files = [path for path in root.rglob("*") if path.is_file()]

    suffix_counts: Counter[str] = Counter()
    dir_sizes: defaultdict[str, int] = defaultdict(int)

    for path in files:
        suffix = path.suffix.lower() or "<no suffix>"
        suffix_counts[suffix] += 1
        for parent in path.relative_to(root).parents:
            if str(parent) != ".":
                dir_sizes[str(parent)] += path.stat().st_size

    largest_files = sorted(files, key=lambda path: path.stat().st_size, reverse=True)[: args.top]
    largest_dirs = sorted(dir_sizes.items(), key=lambda item: item[1], reverse=True)[: args.top]
    archive_dirs = sorted(
        item for item in dir_sizes.items() if any(marker in item[0] for marker in ARCHIVE_MARKERS)
    )

    if args.markdown:
        print("# Repository Inventory\n")
        print("## File Types\n")
        print("| Suffix | Count |")
        print("| --- | ---: |")
        for suffix, count in suffix_counts.most_common():
            print(f"| `{suffix}` | {count} |")

        print("\n## Largest Files\n")
        print("| File | Size |")
        print("| --- | ---: |")
        for path in largest_files:
            print(f"| `{path.relative_to(root)}` | {format_size(path.stat().st_size)} |")

        print("\n## Largest Directories\n")
        print("| Directory | Total Size |")
        print("| --- | ---: |")
        for directory, total_size in largest_dirs:
            print(f"| `{directory}` | {format_size(total_size)} |")

        if archive_dirs:
            print("\n## Potential Archive Directories\n")
            print("| Directory | Total Size |")
            print("| --- | ---: |")
            for directory, total_size in archive_dirs:
                print(f"| `{directory}` | {format_size(total_size)} |")
        return

    print("File types:")
    for suffix, count in suffix_counts.most_common():
        print(f"  {suffix:>10}  {count}")

    print("\nLargest files:")
    for path in largest_files:
        print(f"  {format_size(path.stat().st_size):>10}  {path.relative_to(root)}")

    print("\nLargest directories:")
    for directory, total_size in largest_dirs:
        print(f"  {format_size(total_size):>10}  {directory}")

    if archive_dirs:
        print("\nPotential archive directories:")
        for directory, total_size in archive_dirs:
            print(f"  {format_size(total_size):>10}  {directory}")


if __name__ == "__main__":
    main()
