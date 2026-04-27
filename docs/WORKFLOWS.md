# Workflows

This document describes how to run the Heisenberg NAETH pipeline end-to-end. For per-file details (inputs, outputs, parameters, variant comparisons) see [FILE_REFERENCE.md](FILE_REFERENCE.md).

---

## 0. First-time setup

Create the directory tree expected by all downstream scripts:

```bash
python MakeFolderStruct.py
```

Run this once from the repository root before anything else.

---

## 1. Main pipeline: Heisenberg NAETH

The full pipeline runs in the following order. Steps 4 and 4b are independent of each other and can run in parallel after Step 3.

```
STEP1 → STEP2 → STEP3 → STEP4 ──────────────┐
                   │                          ↓
                   └──── betasearch ──→  sabequation → analysis
```

### Step 1 — Build the coupled-spin basis

```bash
cd Heisenberg
python step1_basis/ClebschLadder_Splitwork2_sparse_parallel_STEP1.py
```

Constructs the |S,M⟩ basis states for an N-qubit chain using Clebsch-Gordan coupling. Results are written to `../statesSM/`.

**Edit before running:** `maxqubits` (system size, default 14).

---

### Step 2 — Diagonalize the Hamiltonian

```bash
python step2_hamiltonian/HeisenbergNNN_BlockDiag_optim_splitM_savebyM_STEP2.py
```

Builds H = J Σ(S·S)_{i,i+1} + 0.5J Σ(S·S)_{i,i+2}, projects onto each (S,M) block, and diagonalizes. Writes the full spectrum and all eigenvector blocks to `./pickles/`.

**Edit before running:** `nqubitsA` (list of system sizes), `J`, `Delta`, `random_frac`.

---

### Step 3 — Compute operator matrix elements

```bash
python step3_operators/HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_nosymmetrize.py
```

Projects the chosen spherical tensor observable onto the eigenbasis. Computes the density of states (DOS) and bins all off-diagonal matrix elements into histograms by (S,S') sector pair and frequency ω. This is the most compute-intensive step. Results go into `./pickles/` and `./Heis_{ObsName}/pickles/`.

**Edit before running:** `nqubits`, `Obs_name` (e.g. `'ObsT00midJD'`), `RemakeObs`.

---

### Step 4 — Compute f² transition functions

Two variants; choose based on what you need downstream.

**For the sabequation pipeline** (writes to `FDT/`):
```bash
python step4_f2/HeisenbergNNN_transition_STEP4_FDT.py
```

**For dual-observable R_AB analysis** (writes to `Heis_*/pickles/`):
```bash
python step4_f2/HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paperV2.py
```

**Edit before running:** `nqubits`, `Obs1_name`, `omega2_step`, `omega2_limits`, `E0s`, `processlimit`.

---

### Step 4b — Find inverse temperature β and chemical potential γ(S)

Runs after Step 2 and is **independent of Steps 3 and 4** — can be started as soon as Step 2 finishes.

```bash
python betasearch/HeisenbergNNN_NEW_FDT_betasearch_SCANbeta02gammaS.py
```

For each spin sector S, finds the chemical potential γ such that the grand-canonical ensemble at (β, γ) matches the target ⟨S⟩. Writes `./pickles/{N}_beta={β}betascanS_betasOutTh.pickle`.

**Edit before running:** `nqubits`, `betas`, `targetSs`.

**Variants** (for exploration, not needed for the main pipeline):
- `_betasearch_SCAN.py` — broad β grid scan without γ
- `_betasearch_SCANbeta02.py` — two-point scan at β=±0.2
- `_betasearch.py` — per-eigenstate β optimizer (diagnostic only, no output saved)
- `_betasearch_gammaSPredict.py` — finite-size scaling of γ(S,N) across multiple N

---

### Step 5 — Assemble the SAB equation

Requires Steps 2, 3, 4, and 4b to be complete.

**Standard run (all S sectors):**
```bash
python sabequation/HeisenbergNNN_NEW_FDT_SABEQUATION_optim_AllS.py
```

Assembles S_AB(ω) from the f² functions and eigenvectors, fits ln(S_AB/S_BA) linearly, and saves `SABEQraw` and `fitlinbeta` pickles to `./FDT/`.

**Edit before running:** `nqubitsA`, `betas`, `Obs1_name`, `OmegaRange`, `deltaOmega`, `thresholdMult`, `checkrange`.

**Variants:**
| Script | When to use |
|--------|-------------|
| `_optim_AllS.py` | Standard run, all S sectors |
| `_optim_AllS_M1.py` | Rank-2 tensor observable (DeltaS=2) |
| `_optim_AllS_MT.py` | Large N (N=18+), multi-process cluster run |
| `_AllS.py` | Older variant without SLSQP refinement |
| `_EThermalbyS.py` | Uses canonical thermal energy per sector instead of gammaS betascan |
| `_MTbyEstate.py` | Per individual eigenstate rather than thermal ensemble |
| `_M1_toMatlab64.py` | Exports results to HDF5 MATLAB format |
| `_toMatlab.py` | Exports results to scipy.io MATLAB format |

---

### Step 6 — Analysis and plots

```bash
python sabequation/HeisenbergNNN_NEW_FDT_SABEQUATION_analyzeEqByS_M1.py
```

Reads `SABEQraw` pickles, extracts effective β per S sector, and produces finite-size scaling figures.

**Variants:**
- `_analyzeEqByS_M1.py` — main script, uses custom matplotlib style + LaTeX, `Projected` method
- `_analyzeEqByS.py` — same but reads betascanS for thermal beta; no custom style
- `_analyzeEq.py` — single system size; uses hard-coded beta dict
- `_analyzeEqByS_EthermbyS.py` — for SABEQraw produced by the `_EThermalbyS` variant

Plot f-functions:
```bash
python plots/HeisenbergNNN_PLOTS_ffunctions.py   # publication figures
python plots/HeisenbergNNN_PLOTS_main.py         # STEP3 histogram overview
python plots/HeisenbergNNN_transition_PLOTS.py   # cross-size comparison
python plots/FDTplot.py                          # FDT ratio inspection
```

---

## 2. Alternative: singlewindow FDT (small systems / eigenstate-specific)

A self-contained alternative pipeline for direct eigenstate FDT verification. Does not use the STEP3 operator-matrix machinery — diagonalizes on-the-fly in a single energy window. Suitable for small N or when inspecting a specific eigenstate.

```bash
python singlewindow/HeisenbergNNN_transition_singlewindow_FDT.py      # auto-select S
python singlewindow/HeisenbergNNN_transition_singlewindow_FDT_pickS.py # manual S selection
python singlewindow/HeisenbergNNN_transition_singlewindow_FDT_PLOTS.py # plot results
```

---

## 3. MATLAB interop

To export an operator matrix from STEP3 to binary CSR files for MATLAB or C++ processing:
```bash
python matlab_conversion/convertToMatlab.py
```

To import binary CSR files back to Python:
```bash
python matlab_conversion/convertToPython.py        # standard
python matlab_conversion/convertToPython_cluster.py # cluster / numba variant
```

---

## 4. Diagnostics

Check which STEP4 f² outputs exist before running sabequation:
```bash
python utils/FDT_readout.py          # single N
python utils/FDT_DataAnalysis.py     # multiple N
```

Inspect any pickle file:
```bash
python tools/inspect_pickle.py path/to/file.pickle
```

Summarise repository contents:
```bash
python tools/repo_inventory.py --top 15
```
