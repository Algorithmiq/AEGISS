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

"""DMRG with exa-dmrg, in the process of the caller.

exa-dmrg is an optional dependency with a compiled, MPI-linked engine: it is imported only when
this backend runs, so that AEGISS works without it.
"""

from __future__ import annotations

import importlib
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from packaging.version import Version
from pyscf import ao2mo, scf

from aegiss.utils.dmrg_utils import _restricted_integrals, _unrestricted_integrals
from aegiss.utils.env import omp_num_threads, scratch_dir
from aegiss.utils.orbital_indices import resolve_nelecas
from aegiss.wavefunction.entropies import DMRGResult

if TYPE_CHECKING:
    from types import ModuleType

    from aegiss.config_dataclasses import DMRGConfig

logger = logging.getLogger(__name__)

# keep in line with the extras in pyproject.toml
_MIN_VERSION = Version("0.1.0b11")
_MAX_SWEEPS = 30
_MAX_PROFILING = 3
_SYMMETRIES = {"SZ": "u1", "SU2": "su2"}
_REORDER = {"noreorder": "off", "fiedler": "fiedler"}


def _load_exa_dmrg() -> ModuleType:
    """Import exa-dmrg and its engine.

    Returns:
        exa_dmrg (ModuleType): The package, with the compiled engine loaded.

    Raises:
        ImportError: If exa-dmrg is missing or too old, if two of its variants are
            installed together, or if there is no MPI library that it can use.
    """
    try:
        exa_dmrg = importlib.import_module("exa_dmrg")
    except ModuleNotFoundError as exc:
        if exc.name != "exa_dmrg":
            raise
        raise ImportError(
            "DMRGConfig(backend='exa') needs exa-dmrg. Install one of the extras "
            "'aegiss[exa]' (CPU), 'aegiss[exa-cu12]' (CUDA 12) or 'aegiss[exa-cu13]' "
            "(CUDA 13), and an MPI library."
        ) from exc
    if Version(exa_dmrg.__version__) < _MIN_VERSION:
        raise ImportError(
            f"AEGISS needs exa-dmrg {_MIN_VERSION} or newer, found {exa_dmrg.__version__}."
        )
    try:
        # the first use of an engine name loads the compiled extension
        _ = exa_dmrg.Dmrg
    except ImportError as exc:
        raise ImportError(
            f"exa-dmrg is installed, but its engine can't be loaded: {exc} "
            "It needs an MPI library, also on one rank, and only one of the extras "
            "'exa', 'exa-cu12' and 'exa-cu13' at a time."
        ) from exc
    return exa_dmrg


def _dense_integrals(
    mf: Any, ncas: int, nelecas: tuple[int, int], *, unrestricted: bool
) -> tuple[list[np.ndarray], float]:
    """Return the integral arrays that the ``Dmrg`` constructor takes, and the core energy.

    One-electron blocks first, then the two-electron ones as ``(ncas,) * 4``: one of each
    for a restricted reference, (alpha, beta) and (aa, ab, bb) for an unrestricted one.
    """
    if unrestricted:
        h1e, packed, ecore = _unrestricted_integrals(mf, ncas, nelecas)
        blocks = [*h1e, *(ao2mo.restore(1, block, ncas) for block in packed)]
    else:
        h1e, g2e, ecore = _restricted_integrals(mf, ncas, nelecas)
        blocks = [h1e, g2e]
    return [np.ascontiguousarray(b, dtype=np.float64) for b in blocks], float(ecore)


def solve_exa(mf: Any, config: DMRGConfig) -> DMRGResult:
    """Solve an active space with exa-dmrg.

    The sweeps stop when the energy changes by less than ``config.conv_tol``, without a
    noise schedule: exa-dmrg has none for SU2, and with SZ it can end in a state of another
    spin. The density matrices are those of the ``M_S = S`` state for both symmetries.

    The engine runs on ``MPI.COMM_WORLD``, so every rank of an MPI run must call this
    function. Rank 0's orbitals are first copied to *mf* on the other ranks: each rank
    converges its own SCF, and degenerate orbitals can differ between them.

    Args:
        mf (pyscf.scf.hf.SCF): Converged mean-field object.
        config (DMRGConfig): Active space and solver settings.

    Returns:
        result (DMRGResult): Energy, spin-resolved 1-RDM and, unless the configuration
            asks for spin-resolved entropies, which don't need them, double occupancies.

    Raises:
        ImportError: If exa-dmrg or the MPI library it needs can't be loaded.
        RuntimeError: If ``config.device`` is ``'gpu'`` and exa-dmrg sees no GPU.
        ValueError: If an unrestricted reference is used with ``symm_type='SU2'``.
    """
    unrestricted = config.unrestricted
    if unrestricted is None:
        unrestricted = isinstance(mf, scf.uhf.UHF)
    if unrestricted and config.symm_type != "SZ":
        raise ValueError(
            "Unrestricted (UHF) integrals require symm_type='SZ', "
            f"got {config.symm_type!r}."
        )

    exa_dmrg = _load_exa_dmrg()
    use_gpu = config.device == "gpu"
    if use_gpu and exa_dmrg.gpu_device_count() == 0:
        # the engine would fall back to the CPU without an error
        raise RuntimeError(
            "DMRGConfig(device='gpu'), but exa-dmrg sees no GPU. It needs the extra "
            "'aegiss[exa-cu12]' or 'aegiss[exa-cu13]' and a matching NVIDIA driver; "
            "use device='cpu' to run without one."
        )

    nelecas = resolve_nelecas(config.nelecas)
    exa_dmrg.sync_orbitals(mf)
    integrals, ecore = _dense_integrals(
        mf, config.ncas, nelecas, unrestricted=unrestricted
    )
    scratch = Path(scratch_dir())
    scratch.mkdir(parents=True, exist_ok=True)

    logger.info(
        "DMRG with exa-dmrg %s on the %s: CAS (ncas=%d, nelecas=%s), symm_type=%s, "
        "max_bond_dim=%d, reorder=%s, %s integrals",
        exa_dmrg.__version__,
        config.device.upper(),
        config.ncas,
        nelecas,
        config.symm_type,
        config.max_bond_dim,
        config.reorder,
        "unrestricted" if unrestricted else "restricted",
    )
    start = time.time()
    session = exa_dmrg.Dmrg(
        *integrals,
        ecore,
        sum(nelecas),
        nelecas[0] - nelecas[1],
        gpu=use_gpu,
        gpu_device="auto",
        sym=_SYMMETRIES[config.symm_type],
        reorder=_REORDER[config.reorder],
        n_threads=omp_num_threads(),
        scratch_dir=str(scratch),
        profiling=min(config.verbosity, _MAX_PROFILING),
    )
    try:
        energy, discarded_weight = session.compute(
            max_bond=config.max_bond_dim, n_sweeps=_MAX_SWEEPS, e_conv=config.conv_tol
        )
        if not session.converged():
            logger.warning(
                "The DMRG energy didn't converge to %.1e Ha in %d sweeps. Raise "
                "max_bond_dim or conv_tol.",
                config.conv_tol,
                _MAX_SWEEPS,
            )
        rdm1 = np.stack(session.make_rdm1())
        # only the 2-RDM has the double occupancies: (ncas,) * 4, so leave it out if possible
        double_occupancies = (
            None
            if config.spin_resolved()
            else np.einsum("iiii->i", session.make_rdm2()[1]).copy()
        )
    finally:
        session.cleanup()
    logger.info(
        "DMRG Energy (%s)\t : %.8f, discarded weight %.2e, in %.3f [s]",
        config.symm_type,
        energy,
        discarded_weight,
        time.time() - start,
    )
    return DMRGResult(energy, rdm1, double_occupancies)
