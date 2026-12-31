# Installation

AEGISS supports Python 3.11 to 3.14 and uses [uv](https://github.com/astral-sh/uv) for
dependency management.

```bash
git clone https://github.com/Algorithmiq/AEGISS.git
cd AEGISS
uv venv
uv sync --no-default-groups   # without the development tools
source .venv/bin/activate
```

## MolTagger: interactive atom tagging

An interactive 3D molecular viewer for selecting atoms and generating PySCF-compatible
`ao_labels` strings ready to paste into `ProjectionConfig`. Requires the `viz` extra:

```bash
uv sync --no-default-groups --extra viz
```

## Using AEGISS with coding agents

AEGISS ships an [agent skill](https://agentskills.io) that teaches coding agents (Claude Code,
Codex, pi and others) the AEGISS workflow: which parameters to choose, which cheap checks to run
before DMRG, and when to hand a long calculation back to you. On request, it also compares the AEGISS
space with an AVAS and an entropy-only selection, with the size and relative cost of each.

```bash
aegiss skill install                  # ./.agents/skills/aegiss: pi, Codex and other agents
aegiss skill install --agent claude   # ./.claude/skills/aegiss: Claude Code
aegiss skill install --user           # in your home directory instead of the project
aegiss skill install --force          # replace an installed copy, e.g. after upgrading AEGISS
```

The installed skill matches the installed AEGISS version and links to the documentation of that
version. Reinstall it with `--force` after upgrading; the agent tells you when the two differ.
Without installing the package, `npx skills add Algorithmiq/AEGISS --skill aegiss` installs the
skill from the `main` branch; that copy links to the latest docs and carries no version stamp.

## Environment variables

Set these before running any calculation to control memory and scratch space:

| Variable | Default | Description |
|---|---|---|
| `OMP_NUM_THREADS` | `4` | OpenMP threads used by block2 |
| `SCRATCH_DIR` | `./tmp` | Directory for DMRG scratch files (MPS/MPO) |
| `MEM` | `4` | Memory budget in **GiB** for block2's internal stack |
| `PYSCF_MAX_MEMORY` | `4000` | PySCF memory budget in **MB** |
| `AEGISS_ORB_BASE` | `0` | Base (`0` or `1`) for displaying and interpreting orbital indices — see [Orbital index base](orbital_indexing.md) |

```python
import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["SCRATCH_DIR"] = "/scratch/my_job"
os.environ["MEM"] = "32"
os.environ["PYSCF_MAX_MEMORY"] = "16000"
```

## Logging

AEGISS uses [structlog](https://www.structlog.org/) over Python's stdlib logging.
Call `configure_logging` once at the top of your script, **before** any AEGISS
import that triggers logging:

```python
import logging
from aegiss.utils.logging import configure_logging

configure_logging(level=logging.INFO)
# configure_logging(level=logging.DEBUG)  # for per-orbital detail
```

Output goes to **stdout** as plain timestamped text. Redirect it to control the
destination:

```bash
python main.py > log.out         # local — save to file
#SBATCH -o slurm-%j.out          # SLURM — output in slurm-<jobid>.out
```

`configure_logging` silences the noisy `matplotlib` and `h5py` loggers automatically.

**Silence AEGISS selectively (e.g. in a notebook):**

```{.python continuation}
logging.getLogger("aegiss").setLevel(logging.WARNING)
```

## Development

```bash
just build --all-extras             # install every dependency group (dev, test, docs, …) + extras
uv run prek install                 # install git hooks
just test                           # run test suite
just coverage                       # run with coverage report
```

A bare `uv sync` installs every dependency group (`dev`, `test`, `docs` and `interactive`); for
less, name the groups: `uv sync --no-default-groups --group test` is enough to run the suite.

Code style is enforced by **ruff** (linting + formatting) and **ty** (type checking).
Both run automatically as git hooks (via [prek](https://github.com/j178/prek)) and in CI.

To build and preview the documentation locally:

```bash
just serve-docs
```
