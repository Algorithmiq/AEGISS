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

## DMRG backends

The DMRG step runs with block2, which AEGISS installs, or with
[exa-dmrg](https://github.com/Algorithmiq/exa-dmrg), which also runs on NVIDIA GPUs. Choose one
with `DMRGConfig`:

```{.python notest}
DMRGConfig(ncas=30, nelecas=30)                                # block2, the default
DMRGConfig(ncas=30, nelecas=30, backend="exa")                 # exa-dmrg on the CPU
DMRGConfig(ncas=30, nelecas=30, backend="exa", device="gpu")   # exa-dmrg on a GPU
```

exa-dmrg comes in three variants. Install the extra that fits your machine, **one at a time**: the
three install the same files.

| Extra | Runs on | Platforms |
|---|---|---|
| `exa` | CPU | Linux (x86_64, aarch64), macOS 15 or newer (arm64) |
| `exa-cu12` | CPU and NVIDIA GPUs, with CUDA 12 | Linux (x86_64, aarch64) |
| `exa-cu13` | CPU and NVIDIA GPUs, with CUDA 13 | Linux (x86_64, aarch64) |

```bash
uv sync --no-default-groups --extra exa    # in a clone of the repository
pip install "aegiss[exa]"                  # from PyPI
```

exa-dmrg has only pre-releases so far. If `uv pip install "aegiss[exa]"` doesn't accept them,
add `--prerelease=allow`. To change the variant, uninstall the old one first.

**MPI.** exa-dmrg needs an MPI library, also for a run on a single node, where it uses
`OMP_NUM_THREADS` threads and needs no `mpiexec`. On a workstation, install the one of the
system (`sudo apt install openmpi-bin`, `brew install open-mpi`); on a cluster, load the module of
the site. The [installation page of exa-dmrg](https://docs.exa-dmrg.algorithmiq.tech/installation)
has the supported versions.

To use several ranks, start the whole script with MPI:

```bash
mpiexec -n 4 python -m mpi4py run.py
```

Every rank must then call `select_aegiss` (or `solve_dmrg`) with the same settings. AEGISS copies
the orbitals of rank 0 to the other ranks, every rank returns the same selection, and only rank 0
writes the cube files, plots and entropies. GPU runs haven't been tested with AEGISS yet.

**Output.** exa-dmrg prints a few lines per run to the standard error, also with `verbosity=0`.

## Environment variables

Set these before running any calculation to control memory and scratch space:

| Variable | Default | Description |
|---|---|---|
| `OMP_NUM_THREADS` | `4` | OpenMP threads used by the DMRG, per MPI rank |
| `SCRATCH_DIR` | `./tmp` | Directory for DMRG scratch files |
| `MEM` | `4` | Memory budget in **GiB** for block2's internal stack; exa-dmrg ignores it |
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
just build-all                      # install every dependency group (dev, test, docs, …) + extras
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
