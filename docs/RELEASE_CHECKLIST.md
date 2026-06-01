# Release Checklist

Use this before making the repository public.

## Must Do

- Confirm the open-source license is still correct.
- Confirm the paper citation and DOI in `README.md` and `CITATION.cff`.
- Confirm which scripts and parameter settings correspond to the published figures.
- Remove any data files that cannot be redistributed.
- Verify that no private paths, usernames, or cluster-specific credentials remain.
- Run `python examples/tiny_heisenberg.py --nqubits 4`.
- Run `pytest`.

## Strongly Recommended

- Tag the commit used for the public release.
- Record the Python version and package versions used for the paper.
- Decide whether large generated outputs should stay in the repo or move to a data archive.
- Mark the exact Heisenberg scripts used for the publication in `docs/WORKFLOWS.md`.

## Nice to Have

- Add more scientific regression tests for known small-system outputs.
- Add a CI workflow once dependency install time is acceptable.
- Package more reusable Heisenberg routines under `eth_toolkit/`.
