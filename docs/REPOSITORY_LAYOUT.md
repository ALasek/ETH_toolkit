# Repository Layout

## Core Directories

- `Heisenberg/`
  Core Heisenberg-chain, NAETH, and FDT paper workflow plus generated data folders and historical branches.
- `matlab/`
  MATLAB utilities used for state construction and selected post-processing steps.
- `statesSM/`
  Spin-sector state data and placeholders.
- `statesSMparts/`
  Intermediate state-construction output.
- `tools/`
  Small helper scripts added during the open-source cleanup to inspect outputs and summarize the repository.

## Top-Level Python Scripts

Recommended top-level entry points:

- `TFIM_scanN_findBetaOnly.py`
- `TFIM_scanN.py`
- `TFIM.py`
- `PlotVars.py`
- `MakeFolderStruct.py`

Exploratory or supporting top-level scripts:

- `Heisenberg.py`
- `HeisenbergNN.py`
- `HeisenbergNNN.py`
- `InitialStateAnomalous.py`
- `Jade_HW.py`
- `GeneratePlaceholdersStatesSM.py`

Likely historical experiments / development tests:

- `SharedClassTest.py`
- `SharedClassTest2.py`
- `SharedClassTest_individuallocks.py`
- `SharedClassTest_stackresults.py`
- `SharedClassTest_stackresultslist.py`
- `Gauusian2Dtest.py`

## Heisenberg Core Files

Best current paper-workflow chain:

- `ClebschLadder_Splitwork2_sparse_parallel_STEP1.py`
- `HeisenbergNNN_BlockDiag_optim_splitM_savebyM_STEP2.py`
- `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3.py`
- `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paperV2.py`
- `HeisenbergNNN_PLOTS_main.py`
- `HeisenbergNNN_transition_R_ab_corr_PLOTS.py`

See also:

- `Heisenberg/README.md`
- `Heisenberg/PAPER_PIPELINE.md`
- `Heisenberg/PIPELINE_MANIFEST.md`

## Heisenberg Subtree Conventions

The `Heisenberg/` directory contains several naming patterns.

- `*_DEBUG.py`, `*_VERIFY.py`, `*_TEST.py`
  Debugging or verification branches.
- `*_paper.py`, `*_paper2.py`, `*_paperV2.py`
  Paper-oriented variants preserved from the original workflow.
- `old code/`
  Explicit archive of superseded scripts.
- `FDT/`, `images/`, `logs/`, `pickles/`
  Output folders and analysis byproducts.
- `sparseMKL/`, `sparsetest/`
  Low-level sparse-matrix experiments and compiled helpers.

## Practical Guidance

- Do not assume identical-looking scripts are all necessary for reproduction. Prefer the workflows in `docs/WORKFLOWS.md`.
- Keep generated results out of the repository unless they are small and intentionally part of the release.
- If you later trim the tree for a public archive, delete only after checking which filenames are referenced by the paper, notebooks, or supplementary material.
