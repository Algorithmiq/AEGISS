# Wavefunction

Correlated wavefunction methods. `select_aegiss` runs its DMRG step with `solve_dmrg`, on the
backend that `DMRGConfig.backend` names (see [DMRG backends](../installation.md#dmrg-backends)). Its
`DMRGResult` gives the energy, the density matrices and the orbital entropies.
`run_dmrg_subprocess` runs block2 directly and returns the energy and the entropies. The others
(`run_mp2`, `run_cisd`, `run_ccsd`) are thin wrappers around PySCF that produce correlated
density matrices for natural orbital localization.

```python
from aegiss.wavefunction import DMRGResult, run_dmrg_subprocess, solve_dmrg
from aegiss.wavefunction import run_ccsd, run_cisd, run_mp2
```

::: aegiss.wavefunction.dmrg.solve_dmrg

---

::: aegiss.wavefunction.entropies.DMRGResult

---

::: aegiss.wavefunction.dmrg_subprocess.run_dmrg_subprocess

---

::: aegiss.wavefunction.methods.run_mp2

---

::: aegiss.wavefunction.methods.run_cisd

---

::: aegiss.wavefunction.methods.run_ccsd
