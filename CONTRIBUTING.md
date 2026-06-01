# Contributing

Thanks for helping improve `ETH_toolkit`. The repository is research software:
changes should preserve the published calculations while making the code easier
to inspect, run, and extend.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

For the original paper scripts without editable install support, use:

```bash
pip install -r requirements.txt
```

## Before opening a pull request

- Run `python examples/tiny_heisenberg.py`.
- Run `pytest`.
- Keep generated pickles, figures, logs, and large numerical outputs out of git.
- Document any scientific parameter changes in the relevant script or docs file.
- Prefer small changes that keep paper defaults intact.

## Style

- Keep comments focused on non-obvious reasoning.
- Avoid broad refactors unless they remove duplicated behavior or make results
  easier to reproduce.
- New reusable code should live under `eth_toolkit/` and have smoke tests.

## Citation

If your work uses this repository, cite the paper and repository metadata in
`CITATION.cff`.
