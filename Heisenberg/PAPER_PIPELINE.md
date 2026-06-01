# Paper Pipeline

This document describes the Heisenberg workflow in terms of data products passed
between the major scripts.

## Overview

The code is structured as a staged pipeline:

1. Build basis states in the coupled-spin basis.
2. Assemble and diagonalize the Hamiltonian in that basis.
3. Construct observables and collect matrix-element statistics.
4. Extract higher-level functions such as `f2` and `R_AB`.
5. Plot final results.

## STEP1: Basis Construction

- Script: `ClebschLadder_Splitwork2_sparse_parallel_STEP1.py`
- Role:
  Constructs basis states labeled by total spin `S` and projection `M` using a
  Clebsch-Gordan ladder/tree construction.
- Main outputs:
  - `../statesSMparts/StatesSplitwork_Q{N}_S={S}_M={M}TEMPpart*.pickle`
  - `../statesSM/StatesSplitwork_Q{N}_S={S}_M={M}.pickle`

These files are the input basis vectors for STEP2.

## STEP2: Hamiltonian Block Diagonalization

- Script: `HeisenbergNNN_BlockDiag_optim_splitM_savebyM_STEP2.py`
- Role:
  Reads STEP1 basis states, constructs Hamiltonian blocks in the `S, M` basis,
  diagonalizes them, and stores both blockwise eigenvectors and solved-spectrum
  metadata.
- Key inputs:
  - `../statesSM/StatesSplitwork_Q{N}_S={S}_M={M}.pickle`
- Main outputs:
  - `./pickles/{N}Q_HeisBlockD_S={S}M={M}splitMSavebyM.pickle`
  - `./pickles/{N}Q_EsolvedHeisBlockD_Delta{Delta}splitMSavebyM.pickle`
  - `./pickles/{N}Q_HeisBlockD_BlockcountsSavebyM.pickle`

These files are the main input to STEP3.

## STEP3: Observable Construction And Matrix-Element Statistics

- Primary script: `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_nosymmetrize.py`
- Likely alternates:
  - `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_finishoffdiag.py`
  - `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_DEBUG.py`

### What STEP3 does

- Reconstructs observable matrices in the solved basis.
- Computes density-of-states information.
- Extracts diagonal matrix elements by `j`.
- Extracts off-diagonal matrix-element histograms by `(j, j')`.
- Writes per-observable outputs into folders such as `Heis_ObsT10mid/`.

### Inputs

- `./pickles/{N}Q_EsolvedHeisBlockD_Delta{Delta}splitMSavebyM.pickle`
- `./pickles/{N}Q_HeisBlockD_BlockcountsSavebyM.pickle`
- `./pickles/{Obs}Q={N}OperatorObsBasisSplitassembleSavebyM*.pickle`

### Outputs consumed later

- `./pickles/Q={N}DOS.pickle`
- `Heis_{Obs}/pickles/Q={N}T_Obs_diag_filterJ={j}_Delta={Delta}Ladder.pickle`
- `Heis_{Obs}/pickles/Q={N} {Obs}Histogram offdiagonal elements s={[j1, j2]}_transition_Delta{Delta}.pickle`
- `Heis_{Obs}/Q={N}jjs_Delta={Delta}.pickle`

These are exactly the file patterns read by STEP4 and the plot scripts.

## STEP4: Extract `f2` And `R_AB`

- Best current candidate: `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paperV2.py`
- Related variants:
  - `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paper.py`
  - `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paper2.py`

### Why `paperV2` looks like the strongest candidate

- It reads STEP3 outputs for two observables.
- It computes nontrivial `f2_1`, `f2_2`, and `R_AB`.
- It writes both single-observable `f2` data and cross-observable `R_AB` data.

By contrast:

- `paper.py` appears to keep much of the second-observable / correlation logic
  commented out.
- `paper2.py` is specialized to `ObsT20mid` and also comments out substantial
  cross-observable output logic.

### Main inputs

- `./pickles/Q={N}DOS.pickle`
- `Heis_{Obs}/pickles/Q={N} {Obs}Histogram offdiagonal elements s={...}_transition_Delta{Delta}.pickle`
- `Heis_{Obs}/pickles/Q={N}T_Obs_diag_filterJ={j}_Delta={Delta}Ladder.pickle`

### Main outputs

- `Heis_{Obs1}/pickles/Q={N}f2_1_s={...} E={E}nu={nu}VAR.pickle`
- `Heis_{Obs2}/pickles/Q={N}f2_2s={...} E={E}nu={nu}VAR.pickle`
- `Heis_{Obs1}/pickles/Q={N}R_AB_{Obs1}{Obs2}_s={...} E={E}nu={nu}VAR.pickle`
- matching plots in `Heis_{Obs}_plots/`

## Plotting

### STEP3 Plots

- Script: `HeisenbergNNN_PLOTS_main.py`
- Reads:
  - `Q={N}DOS.pickle`
  - diagonal-by-`j` pickles
  - off-diagonal histogram pickles
- Produces:
  - variance-ratio plots,
  - scatter plots,
  - histogram plots.

### STEP4 Plots

- Script: `HeisenbergNNN_transition_R_ab_corr_PLOTS.py`
- Reads:
  - STEP4 `f2` and `R_AB` pickles
- Produces:
  - final function plots over `omega`.

## Ambiguities Still To Resolve

- Which exact STEP3 variant produced the paper figures for every observable.
- Whether `PLOTS_main.py` or `PLOTS_main_justNewPlot.py` was used for the final
  paper figures.
- Which parameter sets were used for each system size and observable.

Those ambiguities are recorded more explicitly in
[PIPELINE_MANIFEST.md](./PIPELINE_MANIFEST.md).
