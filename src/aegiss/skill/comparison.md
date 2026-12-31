# Comparing active spaces

Read this only after the user has said yes to the comparison offered in step 5 of the workflow.

No method finds the best active space for every molecule. The comparison puts three selection
criteria side by side, with the size and relative cost of each space, so that the user can choose.
It reuses the mean field, the labels and the saved `soe1.npy`: no new DMRG run.

| Row | Criterion | Comes from |
|---|---|---|
| AEGISS | entropy and AO projection | `active` of step 5 |
| Entropy only (AutoCAS-style) | entropy alone | `screened` of step 5, before the projection |
| AVAS | AO projection alone | PySCF's `avas` with the same labels |

Call the second row "entropy only", never "AutoCAS": the AutoCAS program picks its space from
plateaus in the entropy threshold, on its own initial space. A user who wants its answer has to run it.

## Build the spaces

AVAS takes a flat list of labels, so groups are merged. Its threshold is unrelated to
`contribution`; the value below is PySCF's default. Example with ethylene:

```python
from pyscf.mcscf import avas

from aegiss.active_space import select_by_ao_projection
from aegiss.initial_guess import build_mol, run_scf

mol = build_mol(
    "C 0 0 0.667; C 0 0 -0.667; H 0 0.923 1.238; H 0 -0.923 1.238;"
    " H 0 0.923 -1.238; H 0 -0.923 -1.238",
    basis="sto-3g",
    symmetry=False,
)
mf = run_scf(mol, method="RHF")
label_groups = [["C 2px"]]

# in the workflow, take `active` from step 5 instead
active = select_by_ao_projection(mf, ao_labels=label_groups, contribution=0.5)
spaces = {"AEGISS": (round(mf.mo_occ[active].sum()), len(active))}

flat_labels = [label for group in label_groups for label in group]
ncas, nelecas, avas_mo = avas.avas(mf, flat_labels, threshold=0.2, minao="minao")
spaces["AVAS"] = (int(nelecas), ncas)
assert spaces == {"AEGISS": (2, 2), "AVAS": (2, 2)}
```

The entropy-only row comes from the `screened` of step 5:

```python notest
entropy_only = sorted(index for half in screened for index, _ in half)
spaces["Entropy only"] = (round(mf.mo_occ[entropy_only].sum()), len(entropy_only))
```

The size and relative cost of each space, with the AEGISS space as the reference and the production
bond dimension from [parameters.md](parameters.md#bond-dimension):

```python
from math import comb


def space_cost(nelec, norb, ref_norb, bond_dim, spin=0):
    """Size of a CAS, and the cost of a DMRG sweep relative to a CAS of ref_norb orbitals."""
    nalpha, nbeta = (nelec + spin) // 2, (nelec - spin) // 2

    def sweep(k):
        return k**3 * bond_dim**3 + k**4 * bond_dim**2

    return {
        "determinants": comb(norb, nalpha) * comb(norb, nbeta),
        "qubits": 2 * norb,
        "relative DMRG sweep": round(sweep(norb) / sweep(ref_norb), 1),
    }


# a CAS(20,15) next to a CAS(6,6)
assert space_cost(20, 15, ref_norb=6, bond_dim=500) == {
    "determinants": 9018009,
    "qubits": 30,
    "relative DMRG sweep": 15.9,
}
```

Pass `minao=mol.basis` when step 5 used `PROJECTION_BASIS=None`, and `spin=mol.spin` to
`space_cost`. If `active` is empty there is no reference space: go back to step 5.

For UHF, leave AVAS out and say why: PySCF's `avas` silently uses the alpha orbitals only. Report
AEGISS and entropy only per spin channel.

## Present it

One table: method, CAS(n, m), the orbitals in the user's index base, determinants, qubits, relative
DMRG sweep. AVAS rotates the orbitals, so its row has no indices of the canonical orbitals: write
"rotated" and keep `avas_mo` for the user. Under the table, for each row, one or two sentences on
what its criterion let in or left out, naming the orbitals by character (`mo_ao_contributions`).

What the cost columns mean, to be said with the table:

- **Determinants** set the cost of a conventional CASSCF or CASCI.
- **Relative DMRG sweep** uses the textbook scaling k³M³ + k⁴M² at equal bond dimension M. It is a ratio
  between rows, not a run time, and a larger or more entangled space may also need a larger M.
- **Qubits** is two per orbital (Jordan–Wigner, no reduction). The cost of ADAPT-VQE also depends on the
  number of iterations and measurements, which the size of the space does not give: do not
  estimate it, and do not add the columns into a total.

The spaces are built with different criteria, so a smaller one is not better by itself, and agreement
between rows is not a proof. If the entropies are not verified at the higher bond dimension yet
(step 4), the AEGISS and entropy-only rows carry that caveat.

Then ask which space to take. AEGISS: go on with step 6. Another row: step 6 does not apply; go to
step 7 with that space, its method and its threshold.
