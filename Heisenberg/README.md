# Heisenberg Workflow

This directory contains the core paper workflow, not just exploratory leftovers.

The main difficulty is that the workflow evolved by adding versioned scripts
instead of replacing older ones. As a result, the directory mixes:

- canonical pipeline stages,
- focused rerun / rescue scripts,
- debug branches,
- plotting scripts,
- generated outputs.

This file records the best current map of the paper workflow from the code
itself.

## Recommended Reading Order

1. [PAPER_PIPELINE.md](./PAPER_PIPELINE.md)
2. [PIPELINE_MANIFEST.md](./PIPELINE_MANIFEST.md)

## Best-Guess Canonical Pipeline

1. `ClebschLadder_Splitwork2_sparse_parallel_STEP1.py`
   Builds basis states in the coupled-spin basis and writes split/intermediate
   state data into `../statesSMparts/` and merged state data into `../statesSM/`.
2. `HeisenbergNNN_BlockDiag_optim_splitM_savebyM_STEP2.py`
   Uses the basis states from STEP1 to assemble and diagonalize Hamiltonian
   blocks, then writes block eigenvectors and solved-spectrum metadata to
   `./pickles/`.
3. `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3.py`
   Builds observable matrices in the block basis, computes diagonal/off-diagonal
   statistics, and writes the histogram pickles and `j-j'` sector files used by
   later analysis and plotting.
4. `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paperV2.py`
   Reads the STEP3 histogram outputs and extracts `f2`-type functions and
   cross-observable `R_AB` quantities.
5. `HeisenbergNNN_PLOTS_main.py` and `HeisenbergNNN_transition_R_ab_corr_PLOTS.py`
   Plot STEP3- and STEP4-level outputs respectively.

## Important Caveat

The workflow above is a best-effort reconstruction from the code. It is the
most coherent chain I can identify from filenames and file dependencies, but it
should still be checked against the paper figures and your own notes before it
is presented as the exact reproduction recipe.
