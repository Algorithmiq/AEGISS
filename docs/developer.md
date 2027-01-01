# Architecture

AEGISS narrows a candidate orbital space with two independent criteria and keeps the
orbitals that pass both: the single-orbital entanglement entropy from a DMRG run, and
the weight of each molecular orbital on a user-chosen set of atomic orbitals.

```mermaid
flowchart LR
    scf["initial_guess<br/>build_mol, run_scf"] --> loc["localization<br/>(optional)"]
    loc --> dmrg["wavefunction<br/>solve_dmrg"]
    scf --> dmrg
    dmrg --> soe["active_space.entropy_screening<br/>entropy window"]
    scf --> proj["active_space.ao_projection<br/>AO weights"]
    soe --> sel["active_space.aegiss<br/>select_aegiss"]
    proj --> sel
```

## Package layout

| Module | Role |
| --- | --- |
| `aegiss.initial_guess` | molecule construction and SCF (RHF/UHF/RKS/UKS, solvent, relativistic) |
| `aegiss.localization` | localized orbitals (Boys, Edmiston-Ruedenberg, Pipek-Mezey, IBO, IAO), natural and frozen natural orbitals, all behind the `localize` dispatcher |
| `aegiss.wavefunction` | DMRG behind `solve_dmrg` (`block2main` as a subprocess, or exa-dmrg in the process), the orbital entropies, and correlated wavefunctions (MP2, CISD, CCSD) |
| `aegiss.active_space` | entropy screening, AO projection, and `select_aegiss`, which combines them |
| `aegiss.config_dataclasses` | the `DMRGConfig`, `EntropyConfig`, `ProjectionConfig` and `OutputConfig` inputs, validated on construction |
| `aegiss.utils` | I/O, plotting, environment variables, logging, orbital-index display, MolTagger |

## Conventions that cross modules

- **Orbital indices are 0-based internally.** User-facing indices honour
  `AEGISS_ORB_BASE` (see [Orbital Index Base](orbital_indexing.md)); convert at the
  boundary with `aegiss.utils.orb_display`, never in the middle of an algorithm.
- **Unrestricted references run per spin channel.** Functions that accept a UHF
  mean-field return `{"alpha": ..., "beta": ...}` instead of a single array, and the two
  channels are never reconciled into one spatial index set (see
  [UHF References](uhf.md)).
- **block2 runs out of process.** `wavefunction/dmrg_subprocess.py` writes an FCIDUMP and
  a `block2main` input under `SCRATCH_DIR` and reads the density matrices back, so the
  `block2` Python API is never imported.
- **exa-dmrg runs in the process.** `wavefunction/dmrg_exa.py` passes the integrals to an
  `exa_dmrg.Dmrg` session as arrays. The package is optional, so it is imported only when
  the backend runs, and its engine initializes MPI, also on one rank.
- **The solver ends at `DMRGResult`.** `solve_dmrg` returns the energy, the spin-resolved
  1-RDM and the double occupancies in the input orbital order, and nothing about how the
  solver ran. The entropies are computed from it in `wavefunction/entropies.py`.
- **Configuration is data.** New options go into the matching dataclass, with
  validation in its `__post_init__`, rather than into new keyword arguments of
  `select_aegiss`.

## Extending

- A new localization method goes in `aegiss.localization` and is dispatched from
  `localize`; add it to the localization tables in the tutorials and in
  `docs/api/localization.md`.
- A new screening criterion follows the shape of `entropy_screening` and
  `ao_projection`: a pure function from orbitals to selected indices, plus a config
  dataclass, combined in `select_aegiss`.
- A new DMRG backend is a function from a mean-field object and a `DMRGConfig` to a
  `DMRGResult`, dispatched in `solve_dmrg`.
- A new correlated method for natural orbitals goes in `wavefunction/methods.py` and
  its dispatcher.
