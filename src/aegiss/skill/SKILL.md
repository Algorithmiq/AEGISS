---
name: aegiss
description: AEGISS active-space selection (DMRG entropy screening + AO projection). Use when choosing an active space or CAS for a molecule, adding AEGISS to a pipeline, or comparing AEGISS with AVAS or AutoCAS.
---

# AEGISS active-space selection

AEGISS keeps an orbital in the active space when it is both strongly entangled (single-orbital
entropy from an approximate DMRG run) and built from the atomic orbitals that matter for the
process (AVAS-like projection). Method: [the AEGISS procedure](https://algorithmiq.github.io/AEGISS/latest/).

Pick the branch:

- Choosing an active space for a molecule: follow the **Workflow**.
- The user brings back entropies (`soe1.npy`, e.g. from a step 4 you handed off): resume at the
  margin check in step 4. They already have AEGISS output: start at step 5.
- Building AEGISS into a program or pipeline: read [integration.md](integration.md).
- Explaining AEGISS or how it differs from other methods: read [overview.md](overview.md).
- Comparing the spaces several methods give for the user's molecule: follow the **Workflow**, and
  take the comparison at the end of step 5.

Every number the workflow needs (window size, bond dimensions, thresholds, typical
`ao_labels`, the hand-off limit) is in [parameters.md](parameters.md). Read it before step 1.

## Workflow

Climb the cost ladder: each step is cheaper than the next and its check gates the next. A check
that does not pass sends you back, never forward.

### 0. Environment

- `python -c "import aegiss; print(aegiss.__version__)"` and `command -v block2main`
  (it may also live in the interpreter's venv `bin`, where AEGISS finds it even if the shell does not).
- Compare `aegiss.__version__` with `metadata.aegiss-version` in this file's frontmatter. If
  they differ, tell the user to run `aegiss skill install --force` (with the same `--agent` /
  `--user` options as before). If the field is missing (a copy installed another way), suggest
  `aegiss skill install` for a copy that matches the installed AEGISS.
- `MEM`, `SCRATCH_DIR` and `OMP_NUM_THREADS` must suit the machine:
  [environment variables](https://algorithmiq.github.io/AEGISS/latest/installation/#environment-variables).

Done when: `aegiss` imports, `block2main` is on `PATH` or in the venv's `bin`, and the versions match or the user knows.

### 1. Frame the chemistry

Establish with the user: the process of interest, charge, spin, reference (RHF, or UHF for open
shells), basis, the expected CAS(n, m) range and candidate `ao_labels`
([parameters.md](parameters.md#typical-ao-labels)), grouped by cluster
([parameters.md](parameters.md#atom-labelling)). Ask for what the geometry does not tell you.
Always ask whether the user counts orbitals from 0 or from 1, and run every script with
`AEGISS_ORB_BASE` set to the answer: AEGISS cannot tell, and assumes 0.
To label clusters of atoms or find the molecular plane, suggest
[MolTagger](https://algorithmiq.github.io/AEGISS/latest/moltagger/). If the case is one the
authors have not analysed (bond breaking, lone pairs, main-group radicals), say so: the
selection is exploratory.

Done when: the expected CAS range, the draft labels and the index base are written down in the
conversation.

### 2. Mean field

```python notest
from aegiss.initial_guess import build_mol, run_scf

mol = build_mol("molecule.xyz", basis="cc-pvdz", charge=0, spin=0, symmetry=False)
mf = run_scf(mol, method="RHF")
```

Canonical orbitals are the default; natural orbitals only in the cases
[parameters.md](parameters.md#reference-and-orbitals) lists, and then step 4 also checks that
the window contains the orbitals of interest. Localized orbitals are not an option: the DMRG
window needs energy-ordered orbitals ([why](parameters.md#reference-and-orbitals)).

For UHF, compare ⟨S²⟩ (`mf.spin_square()[0]`) with S(S+1) now. If the deviation is above the limit
in [parameters.md](parameters.md#reference-and-orbitals), stop before any DMRG run, however short:
tell the user both values, that the contamination carries into the entropies, and that the
selection would be exploratory, and ask whether to continue. Asking for UHF is not a yes.

Done when: `mf.converged`; for UHF, ⟨S²⟩ is within the limit, or the user knows the deviation and
chose to continue; the orbital type is decided.

### 3. Projection probe

Seconds, no DMRG: project every MO onto the draft labels and inspect what comes out.

```python
from aegiss.active_space import select_by_ao_projection
from aegiss.initial_guess import build_mol, run_scf
from aegiss.utils.mo_composition import mo_ao_contributions
from aegiss.utils.orb_display import to_display_all

# ethylene in the yz plane: its pi orbitals are built from C 2px
mol = build_mol(
    "C 0 0 0.667; C 0 0 -0.667; H 0 0.923 1.238; H 0 -0.923 1.238;"
    " H 0 0.923 -1.238; H 0 -0.923 -1.238",
    basis="sto-3g",
    symmetry=False,
)
mf = run_scf(mol, method="RHF")
candidates = select_by_ao_projection(mf, ao_labels=["C 2px"], contribution=0.5)
# mo_ao_contributions reads its indices in the user's index base; the selection is 0-based
mo_ao_contributions(mf, to_display_all(candidates), top_n=3, group_by_element=True)
assert list(candidates) == [7, 8]
```

Done when: the candidates include orbitals of the expected character on both sides of the Fermi
level, near the frontier. Extra higher-lying virtuals are expected (the entropy step removes
them). Revise the labels (or the geometry orientation, for `px`/`py`/`pz` labels) and repeat only
when the expected character is missing or the wrong AOs dominate the candidates: DMRG cannot fix
wrong labels. A `ValueError` saying a label matches no AO means the label, the atom's ECP or the
projection basis is wrong ([parameters.md](parameters.md#ao-projection)).

### 4. Cheap DMRG

Window size and bond dimension: [parameters.md](parameters.md#dmrg-window) and
[parameters.md](parameters.md#bond-dimension). If the cheap run itself reaches the
[hand-off limit](parameters.md#hand-off-limit) (parameters.md starts the exploratory run of the
largest windows at the verification bond dimension), do not run it: hand over the snippet below
with the values filled in (and the step 2 lines), not a `select_aegiss` script, and stop. Resume at
the margin check when the user brings back `soe1.npy`.

```python notest
import numpy as np

from aegiss.utils import get_subspaces_from_cas
from aegiss.wavefunction import run_dmrg_subprocess

# Upper-case names are values you take from parameters.md (DMRG window, bond dimension,
# entropy screening); this file deliberately gives none. NELECAS places the window around the
# Fermi level: a centred window has NELECAS == NCAS for a closed shell.
occ, virt = get_subspaces_from_cas(mf, ncas=NCAS, nelecas=NELECAS)
_, soe1 = run_dmrg_subprocess(
    mf, ncas=NCAS, nelecas=NELECAS, max_bond_dim=CHEAP_BOND_DIM, symm_type=SYMM_TYPE,
    reorder=REORDER,
    # spin_resolved=True,  # UHF only, see below
)
np.save("soe1.npy", soe1)  # step 5 retunes on this file, never on a new DMRG run

# window positions run from the lowest occupied to the highest virtual orbital
tau = FRACTION * soe1.max()  # fraction_type="r", global ranking
hot = np.flatnonzero(soe1 >= tau)
margin = min(hot.min(), NCAS - 1 - hot.max())
```

If `block2main` exits with an error, rerun with `verbosity=1`: the default hides its output, and
the exception carries only the exit status.

For `fraction_type="a"` use `tau = FRACTION`; with entropy `ranking="subset"` take the set above
τ_E per half (occupied, virtual), each with its own maximum.

For UHF, decide spin-summed or spin-resolved first
([UHF references](https://algorithmiq.github.io/AEGISS/latest/uhf/#which-to-use)), and tell the user
the choice and the reason; with
`spin_resolved=True`, `soe1` has shape `(2, ncas)` and the margin uses
`np.flatnonzero((soe1 >= tau).any(axis=0))`. Step 6 must then say so with `spin_soe="resolved"`
(`"summed"` otherwise, never `"auto"`).

Then rerun at the verification bond dimension
([parameters.md](parameters.md#bond-dimension)) and compare the sets above τ_E. If that rerun
reaches the [hand-off limit](parameters.md#hand-off-limit), do not run it: tell the user the
selection rests on an unverified cheap run, and let the step 6 script verify it: it saves the
entropies too, so don't write a separate script for them.

Done when: the entropies are saved, `margin` is at least the minimum in
[parameters.md](parameters.md#dmrg-window), and the set above τ_E is unchanged at the
verification bond dimension (or the verification is handed off) — or, if the cheap run itself
reaches the hand-off limit, the user has the snippet above for it and you stop here until they
bring back `soe1.npy`. Otherwise widen the window or raise the bond dimension and
rerun this step.

### 5. Screen and project

```python notest
from aegiss.active_space import select_by_ao_projection, select_by_entropy

screened = select_by_entropy(
    occ,
    virt,
    soe1,
    fraction=FRACTION,
    fraction_type=FRACTION_TYPE,
    ranking=ENTROPY_RANKING,
)
active = select_by_ao_projection(
    mf,
    ao_labels=AO_LABELS,
    projected_basis=PROJECTION_BASIS,
    contribution=CONTRIBUTION,
    contribution_type=CONTRIBUTION_TYPE,
    top_n=TOP_N,  # None when thresholding with CONTRIBUTION
    restricted_space=screened,
)
n_active_electrons = round(mf.mo_occ[active].sum())  # UHF: mf.mo_occ[0][active["alpha"]], per channel
```

Pass every threshold explicitly: `ProjectionConfig` in step 6 defaults to `ranking="subset"`,
which these function calls do not reproduce on their own. To reproduce `ProjectionConfig(ranking="subset")` (needed for `top_n` with an
occupied/virtual balance), project each half separately (`restricted_space=screened[0]`, then
`screened[1]`) and merge the results; this does not depend on the entropy `ranking`. For
spin-resolved entropies use `select_by_spin_entropy` (import it from
`aegiss.active_space.entropy_screening`), whose result is an `{"alpha": ..., "beta": ...}` mapping, and build each half per channel
(`{ch: (win[0], []) for ch, win in screened.items()}`, then `([], win[1])`), as `select_aegiss`
does. Tune `fraction`, `contribution` or `top_n` on the saved `soe1`
([parameters.md](parameters.md#entropy-screening),
[parameters.md](parameters.md#ao-projection)).

Done when: the space passes the [final checks](parameters.md#final-checks), except the CASSCF
occupations (list them in the report or the step 6 script), and survives the
[stability check](parameters.md#stability-check).

#### Optional: compare with other methods

Before step 6, ask the user once: "Do you want to compare this space with what AVAS and an
entropy-only (AutoCAS-style) selection give, with their sizes and relative cost? It needs no new
DMRG run." Do not run it without a yes; a request for a comparison earlier in the conversation is a
yes. If yes, follow [comparison.md](comparison.md). If no, go on to step 6.

### 6. Production run or hand-off

If the production run reaches the [hand-off limit](parameters.md#hand-off-limit), write the
script below with the tuned values, a comment per parameter saying how it was chosen, and the
expected resources (reference runtimes are under the hand-off limit), then stop. Otherwise run
it. Keep the `select_aegiss` call; add your own checks after it. Carry every option chosen in
steps 4 and 5 into the script (the placeholders below), with `SPIN_SOE` explicitly `"summed"` or
`"resolved"`, never `"auto"`.

```python notest
import numpy as np

from aegiss.active_space import select_aegiss
from aegiss.config_dataclasses import DMRGConfig, EntropyConfig, OutputConfig, ProjectionConfig

cheap = np.load("soe1.npy")  # from step 4; loaded first, so a missing file fails before the DMRG

active, soe1 = select_aegiss(
    mol,
    mf,
    dmrg_config=DMRGConfig(
        ncas=NCAS,
        nelecas=NELECAS,
        max_bond_dim=PRODUCTION_BOND_DIM,
        symm_type=SYMM_TYPE,
        reorder=REORDER,
        spin_soe=SPIN_SOE,
    ),
    entropy_config=EntropyConfig(
        fraction=FRACTION, fraction_type=FRACTION_TYPE, ranking=ENTROPY_RANKING
    ),
    projection_config=ProjectionConfig(
        ao_labels=AO_LABELS,
        contribution=CONTRIBUTION,
        contribution_type=CONTRIBUTION_TYPE,
        top_n=TOP_N,
        basis=PROJECTION_BASIS,
        ranking=PROJECTION_RANKING,
    ),
    output_config=OutputConfig(
        saving_folder="./aegiss_output/", save_plots=True, save_entropies=True
    ),
    return_entropies=True,
)

# Verification: the set above τ_E must be the same as in the cheap run of step 4
hot, hot_cheap = (np.flatnonzero(s >= FRACTION * s.max()) for s in (soe1, cheap))
print("same set above the threshold as in the cheap run:", np.array_equal(hot, hot_cheap))
print("margin to the window edge:", min(hot.min(), NCAS - 1 - hot.max()))
```

The verification lines are for `fraction_type="r"` with global ranking and spin-summed entropies:
adapt them as in step 4 for the other cases, and leave out the comparison if the window differs
from the cheap run's. `save_entropies` writes `aegiss_output/aegiss_selection_entropies.npy`
right after the DMRG. If the thresholds need to change, repeat step 5 on that file, not the DMRG.

Done when: the production selection is in hand, or the user has the script and knows how to run
it.

### 7. Report

- CAS(n, m): `m = len(active)`, `n = round(mf.mo_occ[active].sum())`. For UHF, per spin channel:
  the alpha and beta lists must have the same length before they define a CAS
  ([the UHF active space](https://algorithmiq.github.io/AEGISS/latest/uhf/#the-uhf-active-space)).
  Say whether the entropies were spin-summed or spin-resolved, and why.
- The orbitals in the user's index base: `to_display_all(active)` from
  `aegiss.utils.orb_display`, naming the base
  ([orbital index base](https://algorithmiq.github.io/AEGISS/latest/orbital_indexing/)).
  Indices the user gives you go through `from_display_all` first.
- Where orbitals and plots were saved.
- Caveats: the window margin, the threshold stability, the orbital type, the CASSCF occupations
  if checked, ⟨S²⟩ for UHF, and that the selection is exploratory if step 1 or 2 found it so.
- Work that uses the result should cite AEGISS:
  [citing](https://algorithmiq.github.io/AEGISS/latest/citing/).

Done when: the user has every item above.
