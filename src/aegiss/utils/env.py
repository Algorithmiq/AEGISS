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

"""Centralized environment variable configuration for AEGISS resource management."""

from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger(__name__)

_DEFAULT_MEM_GIB = 4


def mem() -> int:
    """Return ``stack_mem`` in bytes from the ``MEM`` environment variable.

    ``MEM`` must be a positive integer number of GiB. If it is unset, not a
    valid integer, zero, or negative, the default of ``_DEFAULT_MEM_GIB`` GiB
    is used instead. Invalid and non-positive values cause a warning to be
    logged before falling back to the default.

    Returns:
        int: The amount of memory in bytes to use for DMRG stack memory.
    """
    raw = os.environ.get("MEM")
    if raw is None:
        return _DEFAULT_MEM_GIB * (1 << 30)

    stripped = raw.strip()
    try:
        mem_gib = int(stripped)
    except ValueError:
        logger.warning(
            "MEM=%r is not a valid integer; using default %d GiB.",
            stripped,
            _DEFAULT_MEM_GIB,
        )
        return _DEFAULT_MEM_GIB * (1 << 30)

    if mem_gib <= 0:
        logger.warning(
            "MEM=%d is not a positive integer; using default %d GiB.",
            mem_gib,
            _DEFAULT_MEM_GIB,
        )
        return _DEFAULT_MEM_GIB * (1 << 30)

    return mem_gib * (1 << 30)


def omp_num_threads() -> int:
    """Return the number of OpenMP threads (``OMP_NUM_THREADS``, default: 4).

    Returns the value of the ``OMP_NUM_THREADS`` environment variable, stripped of leading and trailing whitespace.
    If ``OMP_NUM_THREADS`` is unset or empty after stripping, returns the default value of 4.

    Returns:
        int: The number of OpenMP threads to use.
    """
    value = os.environ.get("OMP_NUM_THREADS", "4").strip() or "4"
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid value for OMP_NUM_THREADS: {value!r}. Expected an integer."
        ) from exc


def scratch_dir() -> str:
    """Return the DMRG scratch directory (``SCRATCH_DIR``, default: ``'./tmp'``).

    Returns the value of the ``SCRATCH_DIR`` environment variable, stripped of leading and trailing whitespace.
    If ``SCRATCH_DIR`` is unset or empty after stripping, returns the default value of ``'./tmp'``.

    Returns:
        str: The DMRG scratch directory path.
    """
    value = os.environ.get("SCRATCH_DIR", "").strip()
    return value or "./tmp"


def pyscf_max_memory() -> int:
    """Return the PySCF max memory in MB (``PYSCF_MAX_MEMORY``, default: 4000).

    Returns the value of the ``PYSCF_MAX_MEMORY`` environment variable, stripped of leading and trailing whitespace.
    If ``PYSCF_MAX_MEMORY`` is unset or empty after stripping, returns the default value of 4000 MB.

    Returns:
        int: The PySCF max memory in MB.
    """
    value = os.environ.get("PYSCF_MAX_MEMORY", "4000").strip() or "4000"
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid value for PYSCF_MAX_MEMORY: {value!r}. Expected an integer number of MB."
        ) from exc


def is_root_rank() -> bool:
    """Return whether this process should write the output files of an MPI run.

    Only the exa-dmrg backend uses MPI, and it initializes MPI when it runs. Without
    mpi4py, before that, and in a run without ``mpiexec``, the process is on its own.

    Returns:
        bool: ``False`` on every rank of ``MPI.COMM_WORLD`` but rank 0.
    """
    # never import it here: that initializes MPI
    mpi = sys.modules.get("mpi4py.MPI")
    if mpi is None or not mpi.Is_initialized() or mpi.Is_finalized():
        return True
    return mpi.COMM_WORLD.Get_rank() == 0
