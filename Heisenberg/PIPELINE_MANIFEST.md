# Pipeline Manifest

This file records the current best guess for which scripts belong to the core
paper workflow and which ones look like alternates.

## Stage Summary

| Stage | Primary Candidate | Confidence | Why |
| --- | --- | --- | --- |
| STEP1 | `ClebschLadder_Splitwork2_sparse_parallel_STEP1.py` | High | Explicitly named STEP1 and writes basis-state files used by STEP2. |
| STEP2 | `HeisenbergNNN_BlockDiag_optim_splitM_savebyM_STEP2.py` | High | Explicitly named STEP2 and reads `statesSM` outputs from STEP1. |
| STEP3 | `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_nosymmetrize.py` | High | Produces DOS, diagonal, off-diagonal, and `jjs` files consumed by STEP4 and plotting scripts. |
| STEP4 | `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paperV2.py` | Medium | Best match for two-observable `f2` + `R_AB` extraction; other paper variants keep more logic commented out. |
| Plotting | `HeisenbergNNN_PLOTS_main.py`, `HeisenbergNNN_transition_R_ab_corr_PLOTS.py` | Medium | Clear consumers of STEP3 and STEP4 outputs, but exact final-figure variants still need confirmation. |

## STEP3 Branches

### Primary

- `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_nosymmetrize.py`

Evidence:

- Writes `Q={N}DOS.pickle`.
- Writes `Heis_{Obs}/pickles/...Histogram offdiagonal...pickle`.
- Writes `Heis_{Obs}/Q={N}jjs_Delta={Delta}.pickle`.
- These exact files are read by STEP4 and the plot scripts.

### Likely Specialized Alternate

- `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_finishoffdiag.py`

Evidence:

- Focused on off-diagonal output generation.
- Hard-coded to `nqubits=18`, `Obs_name='ObsT20mid'`.
- Looks like a repair/rerun branch rather than the general default.

### Debug Branch

- `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_DEBUG.py`

Evidence:

- Name and structure indicate debugging / tracing rather than final production use.

## STEP4 Branches

### Best Current Default

- `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paperV2.py`

Evidence:

- Computes `f2_1`, `f2_2`, and `R_AB`.
- Writes outputs for both observables and the cross-correlation object.
- Keeps the two-observable logic active rather than commented out.

### Earlier / Narrower Variants

- `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paper.py`
- `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paper2.py`

Evidence:

- Both are close relatives of `paperV2`.
- `paper.py` keeps much of the second-observable and `R_AB` logic commented.
- `paper2.py` is specialized to `ObsT20mid` and appears to save only a subset of
  the outputs.

## Plotting Variants

### Main Consumers

- `HeisenbergNNN_PLOTS_main.py`
- `HeisenbergNNN_transition_R_ab_corr_PLOTS.py`

### Possible Alternate

- `HeisenbergNNN_PLOTS_main_justNewPlot.py`

This looks like a rerun / replot helper rather than the core generator.

## Practical Recommendation

For the public-release cleanup, treat the following as the default workflow until
the paper figures are checked manually:

1. `ClebschLadder_Splitwork2_sparse_parallel_STEP1.py`
2. `HeisenbergNNN_BlockDiag_optim_splitM_savebyM_STEP2.py`
3. `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_nosymmetrize.py`
4. `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paperV2.py`
5. `HeisenbergNNN_PLOTS_main.py`
6. `HeisenbergNNN_transition_R_ab_corr_PLOTS.py`

Anything else should currently be documented as an alternate, debug, or
historical branch unless confirmed otherwise.
