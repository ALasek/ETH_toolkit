# Release Checklist

Use this before making the repository public.

## Must Do

- Choose and add an open-source license.
- Add the paper citation and DOI to `README.md`.
- Confirm which scripts and parameter settings correspond to the published figures.
- Remove any data files that cannot be redistributed.
- Verify that no private paths, usernames, or cluster-specific credentials remain.

## Strongly Recommended

- Tag the commit used for the public release.
- Record the Python version and package versions used for the paper.
- Decide whether large generated outputs should stay in the repo or move to a data archive.
- Mark the exact Heisenberg scripts used for the publication in `docs/WORKFLOWS.md`.
- Add one small smoke-test workflow that can run quickly on a laptop.

## Nice to Have

- Convert the main scripts to accept command-line arguments.
- Split shared linear-algebra helpers into a reusable module.
- Add automated tests for the small helper utilities.
- Add a `CITATION.cff` file for GitHub citation support.
