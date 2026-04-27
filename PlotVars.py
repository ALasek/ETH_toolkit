"""Aggregate saved TFIM variance-ratio pickles into a single comparison plot."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_OBSERVABLES = ["Zmid", "Xmid", "ZZmid", "XXmid"]
DEFAULT_WINDOWS = [0.01, 0.03, 0.05, 0.075, 0.1, 0.15]


def load_variance_ratio(path: Path) -> tuple:
    with path.open("rb") as handle:
        return pickle.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nqubits", type=int, default=14, help="System size encoded in the pickle filenames")
    parser.add_argument(
        "--observables",
        nargs="+",
        default=DEFAULT_OBSERVABLES,
        help="Observable suffixes, for example Zmid Xmid ZZmid XXmid",
    )
    parser.add_argument(
        "--windows",
        nargs="+",
        type=float,
        default=DEFAULT_WINDOWS,
        help="Energy-density window sizes used on the x axis",
    )
    args = parser.parse_args()

    for observable_name in args.observables:
        input_path = Path(f"{args.nqubits}Q_VarsRatioPlotObs{observable_name}.pickle")
        vars_ratio, vars_err_rel = load_variance_ratio(input_path)
        plt.errorbar(
            args.windows,
            vars_ratio[0, :],
            yerr=vars_ratio[0, :] * vars_err_rel,
            label=observable_name,
            capsize=3,
        )

    title = f"Q={args.nqubits} All Variance ratios"
    plt.title(title)
    plt.xlabel("Energy density window size")
    plt.ylabel("Off-diag to Diag distr. variance ratio")
    plt.legend()
    plt.savefig(f"{title}.jpg", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
        
