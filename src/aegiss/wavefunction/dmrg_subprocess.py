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

"""DMRG wavefunction retrieval via block2main subprocess."""

# block2 is GPL-3.0-only and AEGISS is Apache-2.0. AEGISS talks to block2 only as a separate
# program: it writes an FCIDUMP and an input file, runs `block2main`, and reads the output
# files back. Never import `block2`/`pyblock2` or link against them, here or anywhere else:
# that would make AEGISS and block2 one combined program under the GPL
# (https://www.gnu.org/licenses/gpl-faq.html#MereAggregation).
# .github/license-exceptions.yml relies on this.

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from pyscf import scf

from aegiss.utils.dmrg_utils import (
    _default_dmrg_schedule,
    _write_fcidump,
    _write_input,
    _write_uhf_fcidump,
)
from aegiss.utils.env import mem, omp_num_threads
from aegiss.utils.env import scratch_dir as get_scratch_dir
from aegiss.utils.orbital_indices import resolve_nelecas
from aegiss.wavefunction.entropies import DMRGResult

logger = logging.getLogger(__name__)

_VALID_SYMM_TYPES = ("SU2", "SZ")
_VALID_REORDER = ("noreorder", "fiedler")


def _read_outputs(scratch_dir: Path, ncas: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Read block2main output files and return ``(energy, pdm1, npc1)``."""
    node0 = scratch_dir / "node0"
    missing = [
        f for f in ("E_dmrg.npy", "1pdm.npy", "1npc.npy") if not (node0 / f).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"block2main output missing in {node0}: {missing}. "
            "Check block2main stderr for errors."
        )
    energy = float(np.load(node0 / "E_dmrg.npy"))
    pdm1 = np.load(node0 / "1pdm.npy")  # (2, ncas, ncas): [0]=alpha, [1]=beta
    npc1 = np.load(node0 / "1npc.npy")  # (2, ncas, ncas)
    if pdm1.shape != (2, ncas, ncas) or npc1.shape != (2, ncas, ncas):
        raise ValueError(
            f"Unexpected block2main output shapes: pdm1={pdm1.shape}, npc1={npc1.shape}; expected (2, {ncas}, {ncas})."
        )
    return energy, pdm1, npc1


def solve_block2(
    mf: Any,
    ncas: int,
    nelecas: int | tuple[int, int],
    max_bond_dim: int = 500,
    symm_type: str = "SZ",
    verbosity: int = 0,
    *,
    unrestricted: bool | None = None,
    reorder: str = "noreorder",
) -> DMRGResult:
    """Solve an active space with ``block2main``, in a subprocess.

    Args:
        mf (pyscf.scf.hf.SCF): Converged mean-field object.
        ncas (int): Number of active orbitals.
        nelecas (int or tuple[int, int]): Number of active electrons (total
            count or ``(nalpha, nbeta)`` pair).
        max_bond_dim (int): Target bond dimension, see :func:`run_dmrg_subprocess`.
        symm_type ({'SU2', 'SZ'}): Spin symmetry, see :func:`run_dmrg_subprocess`.
        verbosity (int): If non-zero, block2main stdout/stderr are forwarded to
            the terminal.
        unrestricted (bool or None): Whether to use unrestricted (UHF) integrals, see
            :func:`run_dmrg_subprocess`.
        reorder ({'noreorder', 'fiedler'}): Orbital ordering, see
            :func:`run_dmrg_subprocess`.

    Returns:
        result (DMRGResult): Energy, spin-resolved 1-RDM and double occupancies, in the
            input order of the orbitals.

    Raises:
        ValueError: If *symm_type* or *reorder* is not a supported value, if
            *unrestricted* is used with ``symm_type='SU2'``, or if
            *max_bond_dim* is not a positive multiple of 4.
        RuntimeError: If the ``block2main`` executable cannot be found.
        subprocess.CalledProcessError: If ``block2main`` exits with a non-zero
            status.
    """
    if symm_type not in _VALID_SYMM_TYPES:
        raise ValueError(
            f"Unsupported symmetry type: {symm_type!r}. Expected one of {list(_VALID_SYMM_TYPES)}."
        )
    if reorder not in _VALID_REORDER:
        raise ValueError(
            f"Unsupported reorder: {reorder!r}. Expected one of {list(_VALID_REORDER)}."
        )

    nalpha, nbeta = resolve_nelecas(nelecas)
    if unrestricted is None:
        unrestricted = isinstance(mf, scf.uhf.UHF)
    if unrestricted and symm_type != "SZ":
        raise ValueError(
            f"Unrestricted (UHF) integrals require symm_type='SZ', got {symm_type!r}. "
            "block2 cannot read an IUHF=1 FCIDUMP in a spin-adapted (SU2) run."
        )

    if symm_type == "SU2" and nalpha != nbeta:
        # block2main writes the 1-RDM of a spin-adapted run as the average over the
        # multiplet: the M_S = S one can't be recovered from it.
        logger.warning(
            "symm_type='SU2' with an open shell (nalpha=%d, nbeta=%d): the density "
            "matrices and the orbital entropies are averaged over the spin multiplet, "
            "and differ from those of the high-spin state. Use symm_type='SZ' for the "
            "high-spin ones.",
            nalpha,
            nbeta,
        )

    scratch = get_scratch_dir()
    n_threads = omp_num_threads()
    stack_mem_gb = mem() / (1024**3)

    bond_dims, noises, thrds = _default_dmrg_schedule(max_bond_dim)
    n_sweeps = len(bond_dims)
    twosite_to_onesite = max(n_sweeps - 2, 0)

    logger.info(
        "----------------DMRG Calculation (symmetry: %s)----------------\n", symm_type
    )
    logger.info(
        "Using pyscf.%s to obtain integrals for DMRG...",
        "UCASCI" if unrestricted else "CASCI",
    )
    logger.info("CAS (ncas=%d, nelecas=%s)", ncas, nelecas)
    logger.info(
        "System parameters: n_sites=%d, n_elec=%d, spin=%d, symm_type=%s",
        ncas,
        nalpha + nbeta,
        nalpha - nbeta,
        symm_type,
    )
    logger.info("Scratch directory: %s", scratch)
    logger.info("Number of threads: %d", n_threads)
    logger.info(
        "DMRG settings: n_sweeps = %d, max_bond_dim = %d, twosite_to_onesite = %d",
        n_sweeps,
        max_bond_dim,
        twosite_to_onesite,
    )
    logger.info("DMRG Noise: init = %s, final = %s", noises[0], noises[-1])
    logger.info("DMRG Threshold: init = %s, final = %s\n", thrds[0], thrds[-1])

    work_dir = Path(scratch) / f"dmrg_subprocess_{time.time_ns()}"
    work_dir.mkdir(parents=True, exist_ok=False)
    fcidump_path = work_dir / "FCIDUMP"
    if unrestricted:
        _write_uhf_fcidump(fcidump_path, mf, ncas, (nalpha, nbeta))
    else:
        _write_fcidump(fcidump_path, mf, ncas, nelecas)

    input_path = work_dir / "dmrg.conf"
    _write_input(
        input_path,
        fcidump_path,
        nalpha + nbeta,
        nalpha - nbeta,
        ncas,
        work_dir,
        bond_dims,
        noises,
        thrds,
        n_threads,
        stack_mem_gb,
        symm_type,
        reorder,
    )

    _venv_bin = Path(sys.executable).parent
    block2main_path = shutil.which("block2main") or (
        str(_venv_bin / "block2main") if (_venv_bin / "block2main").exists() else None
    )
    if block2main_path is None:
        raise RuntimeError(
            "block2main not found in PATH or venv bin directory. "
            "Activate the project venv or add block2main to PATH."
        )

    logger.info("Running block2main: %s %s", block2main_path, input_path)
    t = time.time()
    subprocess.run(  # noqa: S603
        [block2main_path, str(input_path)],
        capture_output=(verbosity == 0),
        check=True,
    )
    logger.info("DMRG completed in %.3f [s]", time.time() - t)

    energy, pdm1, npc1 = _read_outputs(work_dir, ncas)
    logger.info("DMRG Energy (%s)\t : %.8f", symm_type, energy)

    # npc1[0, i, i] = n_i + 2 d_i
    occupations = np.diagonal(pdm1[0] + pdm1[1])
    double_occupancies = (np.diagonal(npc1[0]) - occupations) / 2.0
    return DMRGResult(energy, pdm1, double_occupancies)


def run_dmrg_subprocess(
    mf: Any,
    ncas: int,
    nelecas: int | tuple[int, int],
    max_bond_dim: int = 500,
    symm_type: str = "SZ",
    verbosity: int = 0,
    *,
    unrestricted: bool | None = None,
    get_qmi: bool = True,
    spin_resolved: bool = False,
    reorder: str = "noreorder",
) -> tuple[float, np.ndarray | None]:
    """Run a DMRG calculation via the ``block2main`` subprocess.

    Args:
        mf (pyscf.scf.hf.SCF): Converged mean-field object.
        ncas (int): Number of active orbitals.
        nelecas (int or tuple[int, int]): Number of active electrons (total
            count or ``(nalpha, nbeta)`` pair).
        max_bond_dim (int): Target bond dimension for the DMRG schedule (must
            be a positive multiple of 4).
        symm_type ({'SU2', 'SZ'}): Spin symmetry: ``'SZ'`` adds the
            ``nonspinadapted`` keyword so block2main runs without spin
            adaptation; ``'SU2'`` omits it. For an open shell, ``'SU2'`` gives
            entropies averaged over the spin multiplet, not those of the
            ``M_S = S`` state, and logs a warning.
        verbosity (int): If non-zero, block2main stdout/stderr are forwarded to
            the terminal.
        unrestricted (bool or None): Whether to emit an unrestricted (UHF,
            ``IUHF=1``) FCIDUMP with separate aa/bb/ab and alpha/beta blocks. If
            ``None`` (default), autodetected from ``isinstance(mf, scf.uhf.UHF)``;
            pass ``True``/``False`` to override. UHF requires ``symm_type='SZ'``.
        get_qmi (bool): If ``True``, compute and return single-orbital
            entropies.
        spin_resolved (bool): If ``True``, return separate alpha/beta
            spin-orbital entropies as a ``(2, ncas)`` array (row 0 = alpha,
            row 1 = beta) instead of the spin-summed ``(ncas,)`` vector. Only
            meaningful with *get_qmi*. The spin-summed vector feeds
            :func:`~aegiss.active_space.entropy_screening.select_by_entropy`;
            the ``(2, ncas)`` array feeds
            :func:`~aegiss.active_space.entropy_screening.select_by_spin_entropy`.
            :func:`~aegiss.active_space.aegiss.select_aegiss` sets this from
            :meth:`DMRGConfig.spin_resolved`.
        reorder ({'noreorder', 'fiedler'}): Orbital ordering for block2main.
            ``'noreorder'`` (default) keeps the FCIDUMP order and enables
            ``full_fci_space``; ``'fiedler'`` reorders by the Fiedler vector and
            disables ``full_fci_space`` (that combination can converge to a
            higher local minimum). Output ``1pdm``/``1npc`` are mapped back to
            the input order either way, so per-orbital entropy indexing is
            unaffected.

    Returns:
        energy (float): DMRG ground-state energy.
        soe1 (np.ndarray or None): Single-orbital entropies (``None`` if
            *get_qmi* is ``False``). Shape ``(ncas,)`` by default, or
            ``(2, ncas)`` if *spin_resolved* is ``True``. Two-orbital entropies
            and mutual information are not available from the ``1pdm`` +
            ``1npc`` output; pass them from an external source to any downstream
            plotting functions if needed.

    Raises:
        ValueError: If *symm_type* or *reorder* is not a supported value, if
            *unrestricted* is used with ``symm_type='SU2'``, or if
            *max_bond_dim* is not a positive multiple of 4.
        RuntimeError: If the ``block2main`` executable cannot be found.
        subprocess.CalledProcessError: If ``block2main`` exits with a non-zero
            status.
    """
    result = solve_block2(
        mf,
        ncas=ncas,
        nelecas=nelecas,
        max_bond_dim=max_bond_dim,
        symm_type=symm_type,
        verbosity=verbosity,
        unrestricted=unrestricted,
        reorder=reorder,
    )
    return result.energy, (
        result.entropies(spin_resolved=spin_resolved) if get_qmi else None
    )
