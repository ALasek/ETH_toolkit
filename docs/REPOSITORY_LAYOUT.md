# Repository Layout

This file describes the current public checkout. It intentionally excludes
historical files that are not present in this repository.

## Top level

- `README.md` - project overview, installation, quick example, citation.
- `pyproject.toml` - Python package metadata and test configuration.
- `requirements.txt` - runtime dependencies for the original research scripts.
- `CITATION.cff` - GitHub-compatible software and paper citation metadata.
- `CONTRIBUTING.md` - setup and contribution guidance.
- `MakeFolderStruct.py` - creates generated-output directories.
- `PlotVars.py` - aggregates precomputed variance-ratio pickles.
- `eth_toolkit/` - reusable helper package for small examples and tests.
- `examples/` - quick runnable examples that do not require paper data.
- `tests/` - smoke tests for helpers and tiny-system behavior.
- `tools/` - utility scripts for inspecting pickles and repository contents.
- `docs/` - workflow, file-reference, and release-maintenance documentation.
- `Heisenberg/` - main research scripts for the SU(2)-symmetric Heisenberg workflow.

## Heisenberg subtree

- `step1_basis/` - coupled-spin basis construction.
- `step2_hamiltonian/` - Heisenberg Hamiltonian block diagonalization.
- `step3_operators/` - observable projection and matrix-element statistics.
- `step4_f2/` - transition-function calculations.
- `betasearch/` - inverse-temperature and spin-chemical-potential scans.
- `sabequation/` - generalized FDT/SAB assembly and analysis.
- `singlewindow/` - smaller direct-eigenstate FDT checks.
- `plots/` - plotting scripts for generated data.
- `matlab_conversion/` - Python/MATLAB sparse-data conversion helpers.
- `utils/` - diagnostics for generated outputs.

## Generated outputs

Generated numerical files are ignored by git. Typical output directories include
`statesSM/`, `statesSMparts/`, `Heisenberg/pickles/`, `Heisenberg/logs/`,
`Heisenberg/FDT/`, and per-observable `Heisenberg/Heis_*/pickles/` folders.

Run this from the repository root to create the expected directory tree:

```bash
python MakeFolderStruct.py
```
