# File Reference

This document describes every Python file in the repository: what it computes, what data it reads, what it writes, and how variants within a family differ from each other.

## Observable naming convention

Observables are identified by strings of the form `ObsT{k}{q}mid[JD]`:
- `k` — tensor rank (0 = scalar, 1 = vector, 2 = quadrupole)
- `q` — magnetic quantum number (0, ±1, ±2)
- `mid` — operator evaluated at the chain midpoint
- `JD` suffix — Jordan-Dirac variant

---

## Pipeline overview

The full workflow has two independent branches that share a common foundation (STEP1–3):

```
STEP1  →  STEP2  →  STEP3  →  STEP4  →  sabequation  →  analysis plots
                      │
                      └──  betasearch  →  sabequation
```

**Execution order:**

| Order | Folder | Script | Purpose |
|-------|--------|--------|---------|
| 1 | `step1_basis/` | `ClebschLadder_Splitwork2_sparse_parallel_STEP1.py` | Build coupled-spin basis |
| 2 | `step2_hamiltonian/` | `HeisenbergNNN_BlockDiag_optim_splitM_savebyM_STEP2.py` | Diagonalize Hamiltonian by (S,M) block |
| 3 | `step3_operators/` | `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_nosymmetrize.py` | Project observables onto eigenbasis; compute DOS and off-diagonal histograms |
| 4a | `step4_f2/` | see variants below | Compute f²(E,ω) transition functions |
| 4b | `betasearch/` | see variants below | Find inverse temperature β and spin chemical potential γ per S sector — needs only STEP2 output, so can run in parallel with STEP3/4 |
| 5 | `sabequation/` | see variants below | Assemble and verify the SAB equation; needs STEP2 + STEP3 + STEP4 + betasearch |
| — | `plots/` | various | Visualize results at any stage |
| — | `utils/` | various | Diagnostics and inspection |
| — | `matlab_conversion/` | various | Export/import data for MATLAB |
| — | `singlewindow/` | various | Alternative lightweight pipeline for direct eigenstate FDT (does not use STEP3/4) |

**Correction to the rough workflow description:** `betasearch` only reads STEP2 output (spectrum + eigenvectors) and can run as soon as STEP2 finishes — it does not depend on STEP3 or STEP4. The `sabequation` scripts need all of STEP2, STEP3, STEP4, and betasearch before running.

**Data directories** (relative to `Heisenberg/`, created by `MakeFolderStruct.py`):
- `../statesSM/` — basis state vectors (STEP1 output)
- `../statesSMparts/` — intermediate STEP1 scratch files
- `./pickles/` — spectrum, eigenvectors, DOS, operator matrices (STEP2/3 output)
- `./Heis_{ObsName}/pickles/` — per-observable histograms and f² functions (STEP3/4 output)
- `./FDT/` — f² and SAB equation results
- `./FDT_MATLAB/` — MATLAB export files
- `./logs/` — execution and memory logs

---

## Root-level files

### `MakeFolderStruct.py`
Creates the full directory tree expected by all downstream scripts. **Run this once before anything else.**
- **Reads:** nothing
- **Writes:** `statesSM/`, `statesSMparts/`, `Heisenberg/pickles/`, `Heisenberg/logs/`, `Heisenberg/Heis_ObsT{suffix}mid/pickles/` for all observable suffixes

### `PlotVars.py`
Aggregates pre-saved variance-ratio pickles across observables and plots them against energy-density window size.
- **Reads:** `{N}Q_VarsRatioPlotObs{obs}.pickle`
- **Writes:** `Q={N} All Variance ratios.jpg`
- **Key parameters:** `--nqubits` (default 14), `--observables`, `--windows`

---

## `tools/`

### `tools/inspect_pickle.py`
CLI utility — pretty-prints the structure and array statistics of any `.pickle` file.
- **Usage:** `python inspect_pickle.py path/to/file.pickle`

### `tools/repo_inventory.py`
Prints a size/type inventory of the repository directory tree.
- **Usage:** `python repo_inventory.py [--root .] [--top 15] [--markdown]`

---

## `Heisenberg/step1_basis/`

Constructs the complete set of coupled-spin eigenstates |S,M⟩ for an N-qubit chain using iterative Clebsch-Gordan coupling. States are stored as sparse vectors, one per (S,M) quantum-number sector.

### `ClebschLadder_Splitwork2_sparse_parallel_STEP1.py` ← **production script**
Parallel implementation using `multiprocessing` with a background collector thread. Scales to N=14.
- **Reads:** nothing
- **Writes:**
  - `../statesSMparts/StatesSplitwork_Q{N}_S={S}_{M}TEMPpart*.pickle` (intermediate, auto-cleaned)
  - `../statesSM/StatesSplitwork_Q{N}_S={S}_M={M}.pickle` — final basis vectors per (S,M) block
  - `../statesSMparts/collectthrlog.txt`
- **Key parameters:** `maxqubits = 14`, `writelimit = 2000`, `timeout = 10`, `filelimit = 6`

### `ClebschLadder.py` ← prototype / reference
Serial version of the same computation. Useful for small N and debugging.
- **Reads/Writes:** same file structure but `States_Q{N}_S={S}_M={M}.pickle` (note: no `Splitwork` prefix — not compatible with STEP2 without renaming)
- **Key parameters:** `maxqubits = 6`, `Check = False` (set `True` to verify states against S², Sz)
- **Difference from production:** no parallelism; only feasible up to N≈8; uses a simpler filename without the `Splitwork` prefix that STEP2 expects

---

## `Heisenberg/step2_hamiltonian/`

### `HeisenbergNNN_BlockDiag_optim_splitM_savebyM_STEP2.py` ← **production script**
Builds the NNN Heisenberg Hamiltonian H = J Σ(S·S)_{i,i+1} + 0.5J Σ(S·S)_{i,i+2}, projects it onto each (S,M) block using the STEP1 basis, diagonalizes with `numpy.linalg.eigh`, and saves the full spectrum and all eigenvector blocks.
- **Reads:** `../statesSM/StatesSplitwork_Q{N}_S={S}_M={M}.pickle` for all (S,M) — STEP1 output
- **Writes:**
  - `./pickles/{N}Q_EsolvedHeisBlockD_Delta{Δ}splitMSavebyM.pickle` — full spectrum: array `[energy, S(S+1), M]` per eigenstate
  - `./pickles/{N}Q_HeisBlockD_S={S}M={M}splitMSavebyM.pickle` — eigenvector matrix for block (S,M), float32 sparse CSC
  - `./pickles/{N}Q_HeisBlockD_BlockcountsSavebyM.pickle` — cumulative block offsets (index map)
  - `./logs/LOG{N}.txt`, `./logs/MEMLOG{N}.txt`
- **Key parameters:**
  - `nqubitsA = [8]` — system sizes to run (edit this to change N)
  - `J = 1`, `Delta = 1` — coupling and anisotropy (Δ=1 = isotropic Heisenberg)
  - `random_frac = 0.3` — strengthens one bond by (1+random_frac), breaking integrability

---

## `Heisenberg/step3_operators/`

### `HeisenbergNNN_Refactor_OperatorGenerate_ladders_STEP3_nosymmetrize.py` ← **production script**
Projects a chosen spherical tensor observable onto the energy eigenbasis. Computes the density of states (DOS) and bins all off-diagonal matrix elements `|⟨α|O|β⟩|²` into histograms as a function of energy and frequency ω, split by (S,S') quantum-number sector pairs. This is the most compute-intensive step.
- **Reads:**
  - `./pickles/{N}Q_EsolvedHeisBlockD_Delta{Δ}splitMSavebyM.pickle` — STEP2 spectrum
  - `./pickles/{N}Q_HeisBlockD_S={S}M={M}splitMSavebyM.pickle` — STEP2 eigenvector blocks
  - `./pickles/{N}Q_HeisBlockD_BlockcountsSavebyM.pickle` — STEP2 block index map
  - `./pickles/Q={N}DOS.pickle` — if already exists, skips recomputation
  - `./pickles/{ObsName}Q={N}OperatorObsBasisSplitassembleSavebyM.pickle` — if `RemakeObs=False`, loads cached operator instead of recomputing
- **Writes:**
  - `./pickles/Q={N}DOS.pickle` — density of states per (S,M) sector
  - `./pickles/{ObsName}Q={N}OperatorObsBasisSplitassembleSavebyM.pickle` — full observable matrix in eigenbasis
  - `./pickles/{ObsName}Q={N}OperatorObsBasisSplitassembleSavebyM_PartialLHS.pickle` — partial matrix (left half)
  - `./pickles/{ObsName}Q={N}OperatorObsBasisSplitassembleSavebyM_PartialRHS.pickle` — partial matrix (right half)
  - `./Heis_{ObsName}/pickles/Q={N}T_Obs_diag_filterJ={j}_Delta={Δ}Ladder.pickle` — diagonal matrix elements per sector
  - `./Heis_{ObsName}/pickles/Q={N}{ObsName}Histogram offdiagonal elements s={[j1,j2]}_transition_Delta{Δ}.pickle` — off-diagonal histogram
  - `./Heis_{ObsName}/Q={N}jjs_Delta={Δ}.pickle` — list of all (j1,j2) sector pairs computed
  - `./logs/LOG{N}.txt`, `./logs/MEMLOG{N}.txt`
- **Key parameters:**
  - `nqubits` — system size (set at top of `__main__` block)
  - `Obs_name` — observable string e.g. `'ObsT00midJD'`
  - `RemakeObs = False` — set `True` to force recomputation of the operator matrix
  - `offdiag_chunklimit = 1200` — memory tuning for chunk size

---

## `Heisenberg/step4_f2/`

Computes the ETH f²(E,ω) transition functions from the off-diagonal histograms produced by STEP3. Two main production variants exist; choose based on what you need downstream.

### `HeisenbergNNN_transition_STEP4_FDT.py` ← **use for sabequation pipeline**
Bins all off-diagonal elements into f²(E,ω) resolved by spin-sector pair (j1,j2), writing results to `FDT/`. This format is consumed by the `sabequation/` scripts.
- **Reads:**
  - `./pickles/Q={N}DOS.pickle` — STEP3
  - `./Heis_{ObsName}/pickles/Q={N}{ObsName}Histogram offdiagonal elements s={[j1,j2]}_transition_Delta{Δ}.pickle` — STEP3 histograms
  - `./Heis_{ObsName}/pickles/Q={N}T_Obs_diag_filterJ={j}_Delta={Δ}Ladder.pickle` — STEP3 diagonal elements
  - `./Heis_{ObsName}/Q={N}jjs_Delta={Δ}.pickle` — STEP3 sector list
- **Writes:**
  - `./FDT/Heis_{ObsName}_Q={N}f2_E_omegas_s=[j1,j2] E0={E}nu={ν}.pickle` — `[f2, omegas, j, omega2_step, dvalf2]`
- **Key parameters:** `nqubits`, `Obs1_name`, `omega2_step`, `omega2_limits`, `dvalf2`, `E0s`, `processlimit`

### `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paperV2.py` ← **use for R_AB / dual-observable analysis**
Computes f²₁, f²₂, and the cross-correlation R_AB for two observables simultaneously. Output goes into `Heis_*/pickles/` rather than `FDT/`.
- **Reads:** same class of STEP3 histograms and diagonal element files as above, for both Obs1 and Obs2
- **Writes:**
  - `./Heis_{Obs1}/pickles/Q={N}f2_1_s={j}E={E}nu={ν}VAR.pickle`
  - `./Heis_{Obs2}/pickles/Q={N}f2_2_s={j}E={E}nu={ν}VAR.pickle`
  - `./Heis_{Obs1}/pickles/Q={N}R_AB_{Obs1}{Obs2}_s={j}E={E}nu={ν}VAR.pickle`
- **Key parameters:** `nqubits`, `Obs1_name`, `Obs2_name`, `omega2_step`, `dvalf2`, `processlimit = 120`
- **Difference from `STEP4_FDT.py`:** computes two observables at once and produces the cross-correlation R_AB; output path is `Heis_*/pickles/` not `FDT/`

### `HeisenbergNNN_transition_R_ab_corr_FDT.py` ← single-eigenstate variant
Computes f²(E,ω) for a single manually specified eigenstate (by S and M), writing to `FDT/`. Use this to inspect the f-function at one specific eigenstate rather than averaging over an energy window.
- **Reads:** same STEP3 histograms
- **Writes:** `./FDT/Heis_{ObsName}_Q={N}f2_eigS={S}M={M}.pickle`
- **Key parameters:** `nqubits`, `eigenstateS`, `eigenstateM`
- **Difference from others:** single eigenstate, not energy-window averaged

### `HeisenbergNNN_transition_R_ab_corr_PLOTS.py` ← read-only
Reads f2/R_AB pickles from `Heis_*/pickles/` and produces figures. No new data written.
- **Reads:** f2_1, f2_2, R_AB pickles from `HeisenbergNNN_transition_R_ab_corr_Refactor_parallel_STEP4_paperV2.py`
- **Key parameters:** `nqubitsA`, `Obs1_name`

---

## `Heisenberg/betasearch/`

Determines the inverse temperature β and spin chemical potential γ(S) that characterize each spin sector. Only needs STEP2 output — can run in parallel with STEP3/STEP4.

### `HeisenbergNNN_NEW_FDT_betasearch_SCANbeta02gammaS.py` ← **main production script**
For each target S sector, finds the chemical potential γ such that `Tr[S·e^{-βH-γS}]/Tr[e^{-βH-γS}]` matches the target ⟨S⟩, using `scipy.fsolve`. This is the output consumed by `sabequation/` scripts.
- **Reads:**
  - `./pickles/{N}Q_EsolvedHeisBlockD_Delta1splitMSavebyM.pickle` — STEP2 spectrum
  - `./pickles/{N}Q_HeisBlockD_S={S}M={M}splitMSavebyM.pickle` — STEP2 eigenvectors
  - `./pickles/{N}Q_HeisBlockD_BlockcountsSavebyM.pickle` — STEP2 block map
  - `./pickles/{N}Soperator.pickle` — cached total-S operator (generated and saved on first run)
- **Writes:**
  - `./pickles/{N}_beta={β}betascanS_betasOutTh.pickle` — `[thermalsOut, beta_target, targetSs]` where `thermalsOut[:,0]` = thermal energy per sector, `[:,1]` = γ(S)
  - `./pickles/{N}Soperator.pickle` — total-S operator matrix (cached for reuse)
- **Key parameters:** `nqubits`, `targetSs = np.arange(1, nqubits//2)`, `betas = [0.0]`, `gamma2 = 0.07` (initial γ guess)

### `HeisenbergNNN_NEW_FDT_betasearch_SCAN.py` ← grid scan (no γ)
Scans β over a grid and records E(β) and ⟨S⟩(β) without a chemical potential. Produces a simpler lookup table used by some earlier sabequation variants.
- **Reads:** STEP2 spectrum pickle
- **Writes:** `./pickles/{N}betascan.pickle` — `[betas, Es]`; `./pickles/{N}betascanS.pickle` — `[betas, Ss]`
- **Key parameters:** `nqubits`, `betas = np.arange(-0.5, 0.5, 0.05)`
- **Difference from `SCANbeta02gammaS.py`:** no chemical potential γ; simpler output; used for broad exploration

### `HeisenbergNNN_NEW_FDT_betasearch_SCANbeta02.py` ← narrow two-point scan
Same structure as `_SCAN.py` but restricted to two beta values `[0.2, -0.2]`. Faster when only those two thermal points are needed.
- **Writes:** `./pickles/{N}betascan02_Sav.pickle`, `./pickles/{N}betascanS02_Sav.pickle`
- **Difference from `_SCAN.py`:** two beta values only; targets averaged-spin Sav sector

### `HeisenbergNNN_NEW_FDT_betasearch_PROJECT.py` ← single-N version of gammaS scan
Equivalent to `_SCANbeta02gammaS.py` but hardcoded to a single system size and constructs the S operator on-the-fly instead of loading a cached pickle.
- **Key parameters:** `nqubits = 14`
- **Difference from `_SCANbeta02gammaS.py`:** single N; no cached Soperator

### `HeisenbergNNN_NEW_FDT_betasearch.py` ← per-eigenstate optimizer
Finds β for each individual eigenstate by SLSQP minimization of the canonical free energy. Does not save pickles — produces a scatter plot of β(E) only.
- **Reads:** STEP2 spectrum + eigenvector pickles
- **Writes:** nothing (plot only)
- **Use:** diagnostic / exploratory

### `HeisenbergNNN_NEW_FDT_betasearch_gammaSPredict.py` ← finite-size scaling
Reads `betascanS` output from multiple system sizes and predicts how γ(S,N) scales with N. Read-only; no pickles written. Use for extrapolation to larger N.
- **Reads:** `./pickles/{N}_beta={β}betascanS_betasOutTh.pickle` for multiple N
- **Key parameters:** `nqubitsA = [8, 10, 12]`, `betas = [0.0]`

---

## `Heisenberg/sabequation/`

Assembles the full NAETH SAB equation S_AB(ω) and verifies the generalized FDT ratio ln(S_AB/S_BA) = β·ω. Needs STEP2 + STEP3 + STEP4 + betasearch all complete before running.

### Computation variants

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_optim_AllS.py` ← **standard production script**
Loops over all spin sectors S for a given set of system sizes and betas. Uses betascan output for per-sector thermal energy.
- **Reads:**
  - `./pickles/{N}Q_EsolvedHeisBlockD_Delta1splitMSavebyM.pickle` — STEP2 spectrum
  - `./pickles/{N}Q_HeisBlockD_S={S}M={M}splitMSavebyM.pickle` — STEP2 eigenvectors
  - `./pickles/{N}Q_HeisBlockD_BlockcountsSavebyM.pickle` — STEP2 block map
  - `./pickles/Q={N}DOS.pickle` — STEP3 DOS
  - `./pickles/{N}_beta={β}betascanS_betasOutTh.pickle` — betasearch output
  - `./FDT/Heis_{ObsName}_Q={N}f2_E_omegas_s=[j1,j2] E0={E}nu={ν}.pickle` — STEP4 f² functions
- **Writes:**
  - `./FDT/Heis_{ObsName}SABEQraw_Q={N}beta={β}s={S}.pickle` — `[omegas, S_AB_eq, E0]`
  - `./FDT/Heis_{ObsName}fitlinbeta_Q={N}beta={β}s={S}.pickle` — linear fit of ln(S_AB/S_BA)
- **Key parameters:** `nqubitsA = [12]`, `betas = [0.0]`, `Obs1_name = 'ObsT00midJD'`, `OmegaRange`, `deltaOmega`, `thresholdMult = 0.07`, `checkrange = 500`

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_optim_AllS_M1.py` ← rank-2 tensor variant
Same as `_optim_AllS.py` but configured for the rank-2 tensor observable with `DeltaS=2` (S→S±2 transitions).
- **Key parameters:** `Obs1_name = 'ObsT20mid'`, `DeltaS = 2`, `METHOD = 'Projected'`, `betas = [0.2]`
- **Difference from `_optim_AllS.py`:** different observable rank and DeltaS; uses `Projected` method for reading thermal energies

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_optim_AllS_MT.py` ← multi-process for large N
Multi-process version targeting N=18; offloads the inner correlation sum to `CorrSumTaskbyEav2` worker processes.
- **Key parameters:** `nqubitsA = [18]`, `processlimit = 120`
- **Difference from `_optim_AllS.py`:** `psutil` memory monitoring; worker processes via `multiprocessing.Manager().Queue`; designed for cluster use

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_AllS.py`
Earlier version of the AllS loop; reads betascan output but does not include the full SLSQP optimization present in `_optim_AllS`. Use `_optim_AllS` instead for production runs.
- **Difference from `_optim_AllS.py`:** no per-eigenstate SLSQP refinement; simpler thermal energy lookup

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_EThermalbyS.py`
Variant that reads target energy per S sector from `EthermalAveragebyS` pickles instead of the gammaS betascan.
- **Reads:** additionally `./pickles/{N}EthermalByS_S={S}_beta={β}.pickle` (from `HeisenbergNNN_NEW_FDT_EthermalAveragebyS.py`)
- **Writes:** `...EthermbyS.pickle` output variants
- **Difference from `_optim_AllS.py`:** different source for E₀(S,β): canonical thermal average per sector rather than gammaS optimization

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_MTbyEstate.py`
Computes the SAB equation per individual eigenstate (indexed by `eigindex`) rather than by thermal beta. Use when you need per-eigenstate resolution rather than thermal-ensemble averaging.
- **Writes:** `./FDT/Heis_{ObsName}SABEQraw_Q={N}eigindex={idx}.pickle`
- **Difference from `_optim_AllS.py`:** loop is over individual eigenstates, not thermal betas

### MATLAB export variants

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_M1_toMatlab64.py`
Runs the full SAB computation and exports results to HDF5-backed MATLAB files (v7.3 format, 64-bit) using `h5py`.
- **Writes:** `.h5` files in `./FDT_MATLAB/`
- **Key parameters:** `nqubitsA = [14]`, `betas = [0.0]`, `Obs1_name = 'ObsT00midJD'`

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_toMatlab.py`
Same as `_M1_toMatlab64.py` but uses `scipy.io.savemat` (MATLAB v5, float32).
- **Writes:** `.mat` files in `./FDT_MATLAB/`
- **Difference from `_M1_toMatlab64.py`:** float32 vs float64; `.mat` v5 format vs HDF5

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_toMatlab64.py`
Intermediate variant between the two above. Same output format as `_M1_toMatlab64.py`.

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_TranslateDataMatlab.py`
Prepares SAB data as a MATLAB-compatible dictionary; the `savemat` call is commented out. Currently a non-writing stub — use `_M1_toMatlab64.py` instead if you need MATLAB output.

#### `HeisenbergNNN_NEW_FDT_ConvertmatlabToPickle.py`
Reads MATLAB `.mat` files from `FDT_MATLAB/` and converts them back to Python pickles. The `pickle.dump` line is commented out — edit before use.
- **Reads:** `./FDT_MATLAB/Heis_{ObsName}SABEQraw_Q={N}beta={β}s={S}_DeltaS={DS}_{METHOD}_.mat`
- **Writes:** (currently commented) `./FDT/Heis_{ObsName}SABEQraw_Q={N}beta={β}s={S}_DeltaS={DS}_{METHOD}.pickle`

### Thermal utility

#### `HeisenbergNNN_NEW_FDT_EthermalAveragebyS.py`
Computes the thermally-averaged energy E_th(S,β) = Σ_n E_n e^{-βE_n} / Σ_n e^{-βE_n} restricted to each S sector. Produces input for `_SABEQUATION_EThermalbyS.py`.
- **Reads:** `./pickles/{N}Q_EsolvedHeisBlockD_Delta1splitMSavebyM.pickle` — STEP2 spectrum
- **Writes:** `./pickles/{N}EthermalByS_beta={β}.pickle` — `[validS, plotS]` per β value
- **Key parameters:** `nqubits = 18`, `betas = [-0.2]`

### Analysis scripts

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_analyzeEqByS_M1.py` ← **main analysis script**
Reads `SABEQraw` pickles, fits ln(S_AB/S_BA) linearly to extract effective β, collects `fitlins[N, β, S]` across system sizes for finite-size scaling, and produces publication figures using `NAETH_graphs.mplstyle` + LaTeX.
- **Reads:**
  - `./FDT/Heis_{ObsName}SABEQraw_Q={N}beta={β}s={S}_DeltaS={DS}_{METHOD}.pickle`
  - `./pickles/{N}EthermalByS_beta={β}.pickle`
- **Writes:** plots to screen / files
- **Key parameters:** `nqubitsA = [14, 16, 18]`, `betas = [0.2]`, `DeltaS = 0`, `METHOD = 'Projected'`, `omega_smallcutoff = 0.2`

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_analyzeEqByS.py`
Same structure as `_analyzeEqByS_M1.py` but without the custom stylesheet; reads betascanS output for per-sector thermal beta instead of hard-coded dicts.
- **Reads:** additionally `./pickles/{N}_beta={β}betascanS_betasOutTh.pickle`
- **Key parameters:** `nqubitsA = [12, 14, 16, 18]`, `betas = [0.0]`
- **Difference from `_M1.py`:** no custom matplotlib style; uses betascanS for thermal beta; `fitlins` shape is `[N, β, S]` not `[..., 2]`

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_analyzeEq.py`
Single-system-size version of the analysis; uses hard-coded `betadict12/14/16` dicts for thermal beta values.
- **Key parameters:** `nqubitsA = [16]`, `betas = [-0.2, 0.0, 0.2]`
- **Difference from `_analyzeEqByS.py`:** one N at a time; hard-coded thermal beta dicts

#### `HeisenbergNNN_NEW_FDT_SABEQUATION_analyzeEqByS_EthermbyS.py`
Reads the `EthermbyS`-flavoured SABEQraw pickles (output of `_EThermalbyS.py`) instead of the standard betascan variant.
- **Reads:** `./FDT/Heis_{ObsName}SABEQraw_Q={N}beta={β}s={S}_DeltaS=0_Projected.pickle`
- **Key parameters:** `nqubitsA = [14]`, `Svals = [0,1,2,3,4,5,6]`
- **Difference from `_analyzeEqByS.py`:** reads EthermbyS-flavoured pickles; explicit `Svals` list

---

## `Heisenberg/singlewindow/`

An alternative, self-contained pipeline for direct eigenstate FDT verification. Does **not** use the STEP3 operator-matrix machinery — instead it diagonalizes the Hamiltonian and computes matrix elements in a single energy window on-the-fly. Use this for quick checks on small systems or for eigenstate-specific FDT tests, not for large-scale production runs.

### `HeisenbergNNN_transition_singlewindow.py`
Computes diagonal and off-diagonal matrix element statistics for a single energy window; fits the diagonal to a Gaussian (ETH ansatz). The base singlewindow script — no FDT ratio computation.
- **Reads:** STEP2 spectrum and eigenvector pickles
- **Writes:** diagonal element pickle; JPEG plots in `Heis_{ObsName}/`
- **Key parameters:** `nqubitsA = [12]`, `Obs_name = 'ObsT20mid'`, `E_window = 2`, `Delta = 1`, `random_frac = 0.3`

### `HeisenbergNNN_transition_singlewindow_FDT.py`
Combines off-diagonal matrix element computation with FDT ratio calculation for a single eigenstate and energy window. Saves S_AB(ω) and the fitted β.
- **Reads:** STEP2 spectrum and eigenvector pickles; `./Heis_{ObsName}/Q={N}jjs_Delta={Δ}.pickle` (STEP3)
- **Writes:** `./FDT/Heis_{ObsName}SAB_Q={N}eigindex={idx}.pickle`; `./FDT/Heis_{ObsName}fitlinbeta_Q={N}eigindex={idx}.pickle`
- **Key parameters:** `nqubitsA = [14]`, `Obs1_name = 'ObsT10mid'`, `E_window = 2`

### `HeisenbergNNN_transition_singlewindow_FDT_pickS.py`
Same as `_singlewindow_FDT.py` but allows manually specifying the target spin sector S via `s0choose`.
- **Key parameters:** `nqubitsA = [10]`, `s0choose` (manual S selection)
- **Difference from `_FDT.py`:** manual S selection; smaller default system size

### `HeisenbergNNN_transition_singlewindow_degenfix_V2_ladders.py`
Computes ladder operator (S±) matrix elements in a single energy window with degeneracy handling. Saves diagonal element distributions.
- **Reads:** STEP2 pickles
- **Writes:** `Obs_diag_global` pickle tagged `...Ladder.pickle`
- **Key parameters:** `nqubitsA = [10]`, `Obs_name = 'ObsT1mid'`

### `HeisenbergNNN_transition_singlewindow_FDT_PLOTS.py`
Read-only. Reads pickles from `./FDT/` produced by the singlewindow FDT scripts and plots S_AB(ω), ln(S_AB/S_BA), and fitted β.
- **Reads:** `./FDT/Heis_{ObsName}SAB_Q={N}eigindex={idx}.pickle`
- **Key parameters:** `nqubitsA = [14]`, `Obs1_name = 'ObsT10mid'`

---

## `Heisenberg/plots/`

All plotting scripts are read-only (no pickles written). Run after the relevant computation steps are complete.

### `HeisenbergNNN_PLOTS_main.py`
Master plotting script for STEP3 outputs. Reads DOS, diagonal element distributions, and off-diagonal histograms; produces figures of matrix-element statistics.
- **Reads:** STEP2 spectrum; STEP3 DOS, diagonal, and histogram pickles
- **Key parameters:** `nqubitsA = [18]`, `Obs1_name`

### `HeisenbergNNN_PLOTS_ffunctions.py`
Extended f-function plotting using `NAETH_graphs.mplstyle` and LaTeX labels. Targeted at final paper figures.
- **Reads:** STEP4 f²₁ pickles from `Heis_*/pickles/`; STEP2 spectrum
- **Key parameters:** `nqubitsA = [18]`, `Obs1_name = 'ObsT00midJD'`, `betas = [-0.2, 0.0, 0.2]`
- **Difference from `_PLOTS_main.py`:** custom stylesheet + LaTeX; reads f² from STEP4 rather than STEP3 histograms

### `HeisenbergNNN_transition_PLOTS.py`
Reads diagonal and off-diagonal element pickles and produces comparison plots across system sizes.
- **Reads:** STEP3 histogram and diagonal pickles for multiple N
- **Key parameters:** `nqubitsA = [8, 10, 12]`, `Obs_name = 'ObsT11mid'`

### `FDTplot.py`
Reads SABEQraw and fitlinbeta pickles and plots the FDT ratio and β fit for inspection.
- **Reads:** `./FDT/Heis_{ObsName}SABEQraw_*.pickle`; `./FDT/Heis_{ObsName}fitlinbeta_*.pickle`

---

## `Heisenberg/utils/`

### `DOScalculations.py`
Loads pre-computed DOS pickles for N=10, 12, 14 and plots diagonal variance vs N, DOS maximum vs N, and their product per spin sector S.
- **Reads:** `./pickles/Q={N}DOS.pickle` for each N
- **Writes:** JPEG plots `DOS_var_vsQ.jpg`, `DOS_DOS_vsQ.jpg`, `DOS_varTimesDOS_vsQ.jpg`

### `FDT_readout.py`
Scans `./FDT/` for existing f² pickle files and prints which (E0, s) combinations have been computed. Use to check STEP4 progress before running sabequation.
- **Reads:** `./FDT/Heis_{ObsName}_Q={N}f2_E_omegas_s=* E0=*nu=*.pickle` (via glob)
- **Key parameters:** `nqubits = 14`, `Obsname = 'ObsT00midJD'`

### `FDT_DataAnalysis.py`
Multi-N version of `FDT_readout.py`; loops over a list of system sizes.
- **Key parameters:** `nqubitsA = [12]`
- **Difference from `FDT_readout.py`:** list of N rather than single value

### `FDT_extrapolateBeta.py`
Empty stub file. No functional content; may be deleted before release.

---

## `Heisenberg/matlab_conversion/`

Tools for exchanging data between Python and MATLAB or cluster C++ code via binary CSR format.

### `convertToMatlab.py`
Exports the observable operator matrix (LHS partial pickle from STEP3) to binary CSR files loadable by MATLAB or C++.
- **Reads:** `./pickles/{ObsName}Q={N}OperatorObsBasisSplitassembleSavebyM_PartialLHS.pickle`
- **Writes:** `./pickles/{N}PartialLHS_data.bin`, `_indices.bin`, `_indptr.bin`
- **Key parameters:** `nqubits = 12`, `Obs_name = 'ObsT10mid'`, `tofp16 = False`

### `convertToPython.py`
Reads binary CSR files written by MATLAB or C++ back into Python as a sparse matrix and saves as a pickle.
- **Reads:** `./pickles/{N}Output_nnz.bin`, `_data.bin`, `_indices.bin`, `_indptr.bin`
- **Writes:** `./pickles/{ObsName}Q={N}OperatorObsBasisSplitassembleSavebyM_MKL.pickle`
- **Key parameters:** `nqubits = 18`, `Obs_name = 'ObsT10mid'`

### `convertToPython_cluster.py`
Cluster version of `convertToPython.py`. Functionally identical but imports `numba` for potential JIT acceleration.
- **Difference from `convertToPython.py`:** `numba` import; otherwise the same

---

## `Heisenberg/FDT/`

### `FDT/renameDeltaS.py`
One-off batch-rename utility that inserts `_DeltaS=0` into filenames of `Heis_ObsT00midJDSABEQraw_*_Projected.pickle` files. Not part of the analysis pipeline.
