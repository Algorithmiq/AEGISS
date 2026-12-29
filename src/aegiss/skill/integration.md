# Integrating AEGISS

Read this when AEGISS is one step of a larger program: a workflow engine, a quantum-computing
stack, a library function.

## Entry points

| Call | Runs DMRG | Returns |
|---|---|---|
| `aegiss.active_space.select_aegiss(mol, mf, dmrg_config, entropy_config, projection_config, output_config)` | yes, on every call | active orbital indices; with `return_entropies=True`, `(active, soe1)` |
| `aegiss.active_space.select_by_ao_projection(mf, ao_labels, ..., restricted_space=None)` | no | active orbital indices |
| `aegiss.wavefunction.run_dmrg_subprocess(mf, ncas, nelecas, ...)` | yes | `(energy, soe1)` |
| `aegiss.utils.get_subspaces_from_cas(mf, ncas, nelecas)` | no | `(occ, virt)` index arrays of the window, the input of the two calls below |
| `aegiss.active_space.select_by_entropy(occ, virt, soe1, ...)` | no | `(occ, virt)` lists of `(index, entropy)`, a valid `restricted_space` |
| `aegiss.active_space.entropy_screening.select_by_spin_entropy(occ, virt, soe1, ...)` | no | `{"alpha": (occ, virt), "beta": (occ, virt)}`, a valid `restricted_space`; for the `(2, ncas)` entropies of `run_dmrg_subprocess(..., spin_resolved=True)` |

To try several thresholds, run DMRG once and screen its `soe1` repeatedly instead of calling
`select_aegiss` again. For a long run also set `OutputConfig(save_entropies=True)`, which writes
`soe1` to `<saving_folder>/<saving_prefix>_entropies.npy` before any later step can fail.
Signatures and options: [API reference](https://algorithmiq.github.io/AEGISS/latest/api/). Pass every threshold
explicitly: the values are choices for the system, and `ProjectionConfig` defaults to
`ranking="subset"`, which a plain `select_by_ao_projection` call does not reproduce (see the
"Any run" rows of [parameters.md](parameters.md#entropy-screening) and
[parameters.md](parameters.md#ao-projection)). An AO label that matches no AO of the
projection basis raises `ValueError`; `select_aegiss` checks this before the DMRG run. To report
the weight of each orbital, call `select_by_ao_projection(..., return_contributions=True)`, which
returns `(selection, contributions)`.

`nelecas` is a total or an `(nalpha, nbeta)` tuple. An odd total becomes a high-spin doublet. With
an unrestricted reference `nalpha - nbeta` must equal the spin of the reference, or the call raises
`ValueError`: pass the tuple for anything beyond a doublet.

## Return values

- Restricted reference: a sorted `np.ndarray` of 0-based MO indices.
- Unrestricted reference: `{"alpha": np.ndarray, "beta": np.ndarray}`, two independent lists:
  index *k* is a different MO in each, so never merge them. An unrestricted CAS needs the same
  number of alpha and beta orbitals, which AEGISS does not enforce: check the lengths and
  adjust the selection, then build `UCASCI`/`UCASSCF` with
  `mc.sort_mo((list(alpha), list(beta)), base=0)`. PySCF's NEVPT2 does not accept an
  unrestricted CAS ([the UHF active space](https://algorithmiq.github.io/AEGISS/latest/uhf/#the-uhf-active-space)).
- No orbital passes the entropy screening: `select_aegiss` returns an empty flat `np.ndarray`, for
  an unrestricted reference too. `select_by_ao_projection` keeps the mapping for an unrestricted
  reference, with empty arrays. Check for both before indexing or unpacking.
- The indices are NumPy integers, which `json.dumps` rejects: write `active.tolist()` (per channel
  for the mapping).

## Orbital indices

Every index the API returns is 0-based. Convert only at the user boundary, with `to_display_all`
(output) and `from_display_all` (input) from `aegiss.utils.orb_display`, which follow
`AEGISS_ORB_BASE` or `aegiss config set-base`
([orbital index base](https://algorithmiq.github.io/AEGISS/latest/orbital_indexing/)).

Ask the user whether they count orbitals from 0 or from 1. Everything the program shows to people
(messages, logs, errors, docstrings, your own summary) goes through `to_display_all` and names the
base, `orbital_base()` from the same module. Tell the user to set `AEGISS_ORB_BASE` to their base:
AEGISS assumes 0.

Two inputs count as user input and are read in that base: a `restricted_space` of plain integers
(`(index, entropy)` pairs are 0-based) and the orbitals given to `mo_ao_contributions`. Pass
0-based indices to them through `to_display_all`, or a user's `aegiss config set-base 1` shifts them.
A program that shows no indices to a user can instead set `AEGISS_ORB_BASE=0` in its environment
before the first AEGISS call: it takes precedence over the config file.

PySCF's `sort_mo` assumes 1-based indices unless given `base=0`.

## DMRG runs as a subprocess

- `block2main` (installed with the pinned `block2` wheel) must be on `PATH` or in the `bin` of the
  venv that runs AEGISS; nothing imports `block2` in Python.
- Each call works in its own `SCRATCH_DIR/dmrg_subprocess_<ns timestamp>` folder and leaves it
  behind: long-running or parallel pipelines should give each job its own `SCRATCH_DIR` and
  clean it up.
- `MEM` and `OMP_NUM_THREADS` size the run
  ([environment variables](https://algorithmiq.github.io/AEGISS/latest/installation/#environment-variables)).
- Results depend on the `block2` version, which AEGISS pins.
- Pass `verbosity=1` (also a field of `DMRGConfig`). With the default 0 the output of `block2main` is
  captured and dropped, and a failure surfaces only as "returned non-zero exit status 1".
- There is no time limit. A program with a deadline must run the call in a process group of its own
  and stop the group, so that `block2main` stops too.
- `ImportError: libmkl_intel_lp64.so.2` from `block2main` on x86-64 Linux: the environment lacks MKL.
  A `uv.lock` can miss it, because only the x86-64 Linux wheel of `block2` declares it. Copy the
  `[[tool.uv.dependency-metadata]]` entry for `block2` from the `pyproject.toml` of
  [AEGISS](https://github.com/Algorithmiq/AEGISS) into the project's own, then lock and sync again.

## Logging

AEGISS logs through the standard library, to loggers under `aegiss`. A host program should attach
its own handler to `logging.getLogger("aegiss")` and set its level. Do not call
`configure_logging` there: it replaces the handlers of the root logger.

## From selection to CASSCF

```python
from pyscf import mcscf

from aegiss.active_space import select_by_ao_projection
from aegiss.initial_guess import build_mol, run_scf

mol = build_mol(
    "C 0 0 0.667; C 0 0 -0.667; H 0 0.923 1.238; H 0 -0.923 1.238;"
    " H 0 0.923 -1.238; H 0 -0.923 -1.238",
    basis="sto-3g",
    symmetry=False,
)
mf = run_scf(mol, method="RHF")
# select_aegiss returns the same type; the projection alone keeps this example fast
active = select_by_ao_projection(mf, ao_labels=["C 2px"], contribution=0.5)

ncas = len(active)
nelecas = round(mf.mo_occ[active].sum())
mc = mcscf.CASSCF(mf, ncas, nelecas)
mc.kernel(mc.sort_mo(active, base=0))
assert (ncas, nelecas, mc.converged) == (2, 2, True)
```
