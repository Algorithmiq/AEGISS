# Copyright 2026 Algorithmiq
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Backend-neutral entry point of the DMRG step."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from aegiss.wavefunction.dmrg_exa import solve_exa
from aegiss.wavefunction.dmrg_subprocess import solve_block2

if TYPE_CHECKING:
    from aegiss.config_dataclasses import DMRGConfig
    from aegiss.wavefunction.entropies import DMRGResult


def solve_dmrg(mf: Any, config: DMRGConfig) -> DMRGResult:
    """Solve the active space of *config* with the DMRG backend that it names.

    The result doesn't depend on how the solver runs or orders the orbitals, so that
    everything after the solve, such as the entropies, is the same for every solver.

    Args:
        mf (pyscf.scf.hf.SCF): Converged mean-field object.
        config (DMRGConfig): Active space and solver settings.

    Returns:
        result (DMRGResult): Energy, spin-resolved 1-RDM and double occupancies.
    """
    if config.backend == "exa":
        return solve_exa(mf, config)
    return solve_block2(
        mf,
        ncas=config.ncas,
        nelecas=config.nelecas,
        max_bond_dim=config.max_bond_dim,
        symm_type=config.symm_type,
        verbosity=config.verbosity,
        unrestricted=config.unrestricted,
        reorder=config.reorder,
    )
