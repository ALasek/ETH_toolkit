# NATS_ETH

Numerical tools for ETH and non-Abelian thermalization calculations in spin-chain models, accompanying the paper:

> **Kubo-Martin-Schwinger relation for energy eigenstates of SU(2)-symmetric quantum many-body systems**  
> Jae Dong Noh, Aleksander Lasek, Jade LeSchack, Nicole Yunger Halpern  
> *APL Quantum* **3**, 026103 (2026)  
> https://pubs.aip.org/aip/apq/article/3/2/026103/3386412/Kubo-Martin-Schwinger-relation-for-energy

## What this code does

The code implements the Non-Abelian Thermal State (NATS/NAETH) framework for the spin-1/2 Heisenberg chain with next-nearest-neighbour (NNN) couplings. It constructs the coupled-spin eigenbasis, diagonalizes the Hamiltonian by (S,M) sector, computes spherical tensor operator matrix elements, and verifies a generalized fluctuation-dissipation theorem (FDT) for eigenstates carrying non-zero total spin S.

The pipeline is organized as five stages:

1. **Basis generation** — coupled-spin |S,M⟩ basis via Clebsch-Gordan coupling (`step1_basis/`)
2. **Hamiltonian diagonalization** — block-diagonal NNN Heisenberg spectrum and eigenvectors (`step2_hamiltonian/`)
3. **Operator matrix elements** — spherical tensor operators projected onto the eigenbasis; DOS and off-diagonal histograms (`step3_operators/`)
4. **f² transition functions** — ETH f²(E,ω) binned by spin-sector pair (`step4_f2/`)
5. **SAB equation** — full NAETH FDT ratio assembled and fitted (`sabequation/`); inverse temperature β and spin chemical potential γ determined separately (`betasearch/`)

All data files are regenerated from scratch by the code. No pre-computed data is distributed with this repository.

## Repository structure

```
Heisenberg/
├── step1_basis/          Clebsch-Gordan basis construction
├── step2_hamiltonian/    NNN Heisenberg block-diagonalization
├── step3_operators/      Observable matrix elements and DOS
├── step4_f2/             f²(E,ω) transition function computation
├── betasearch/           Inverse temperature and chemical potential fits
├── sabequation/          SAB equation assembly, analysis, and MATLAB export
├── singlewindow/         Alternative single-eigenstate FDT pipeline (small N)
├── plots/                Plotting scripts (read-only, run after computation)
├── matlab_conversion/    Python ↔ MATLAB data conversion utilities
└── utils/                Diagnostics and data inspection
MakeFolderStruct.py       Creates all required output directories
PlotVars.py               Variance-ratio aggregation plot
docs/                     Full workflow and file reference documentation
tools/                    Pickle inspector and repository inventory
```

## Quick start

**1. Create a Python environment and install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Create the expected output directory tree:**
```bash
python MakeFolderStruct.py
```

**3. Run the pipeline** — see [docs/WORKFLOWS.md](docs/WORKFLOWS.md) for the full step-by-step guide. In brief:
```bash
cd Heisenberg
python step1_basis/ClebschLadder_Splitwork2_sparse_parallel_STEP1.py
python step2_hamiltonian/HeisenbergNNN_BlockDiag_optim_splitM_savebyM_STEP2.py
python step3_operators/HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_nosymmetrize.py
# then step4_f2/ and betasearch/ (can run in parallel)
# then sabequation/
```

**Parameters** (system size, observable name, β values, etc.) are set by editing constants near the top of each script. See [docs/FILE_REFERENCE.md](docs/FILE_REFERENCE.md) for the key parameters in each file.

## Documentation

- [docs/WORKFLOWS.md](docs/WORKFLOWS.md) — step-by-step execution guide with command examples
- [docs/FILE_REFERENCE.md](docs/FILE_REFERENCE.md) — every file described: inputs, outputs, parameters, and variant comparisons

## Notes

- Scripts are configured by editing constants at the top of each file rather than via command-line arguments. This is intentional: the release preserves the scripts close to the versions used in the paper.
- Large production runs (N=16, 18) are compute- and memory-intensive. The multi-process variants in `step3_operators/` and `sabequation/` are designed for cluster use.
- Some analysis steps optionally export to MATLAB via `sabequation/*toMatlab*.py` and `matlab_conversion/`.

## Citation

If you use this code, please cite:

```
Jae Dong Noh, Aleksander Lasek, Jade LeSchack, Nicole Yunger Halpern,
"Kubo-Martin-Schwinger relation for energy eigenstates of SU(2)-symmetric quantum many-body systems",
APL Quantum 3, 026103 (2026).
https://pubs.aip.org/aip/apq/article/3/2/026103/3386412/
```

## License

MIT License — see [LICENSE](LICENSE).
