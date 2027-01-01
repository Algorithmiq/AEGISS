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

"""The result of a DMRG run, and the orbital entropies computed from it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Eigenvalues below this contribute nothing: it also drops the tiny negative ones of a
# truncated run.
_MIN_EIGENVALUE = 1e-14


def _von_neumann(eigenvalues: np.ndarray) -> np.ndarray:
    """Sum ``-w ln w`` over the first axis of *eigenvalues*."""
    w = np.where(eigenvalues > _MIN_EIGENVALUE, eigenvalues, 1.0)
    return -np.sum(w * np.log(w), axis=0)


def spatial_orbital_entropies(
    rdm1: np.ndarray, double_occupancies: np.ndarray
) -> np.ndarray:
    """Compute the spin-summed single-orbital entropies.

    Each *spatial* orbital is a 4-state subsystem (empty, alpha, beta, double). For a
    state with fixed particle number and spin projection its reduced density matrix is
    diagonal, and the spin occupations and the double occupancy ``d`` give its
    eigenvalues: ``1 - n_alpha - n_beta + d``, ``n_alpha - d``, ``n_beta - d`` and ``d``.

    Args:
        rdm1 (np.ndarray): Spin-resolved 1-RDM, ``(2, ncas, ncas)`` (alpha, beta).
        double_occupancies (np.ndarray): Double occupancy of each orbital, ``(ncas,)``.

    Returns:
        entropies (np.ndarray): Single-orbital entropies, ``(ncas,)``.
    """
    n_alpha, n_beta = np.diagonal(rdm1, axis1=1, axis2=2)
    d = double_occupancies
    return _von_neumann(
        np.stack([d, n_alpha - d, n_beta - d, 1.0 - n_alpha - n_beta + d])
    )


def spin_orbital_entropies(rdm1: np.ndarray) -> np.ndarray:
    """Compute the spin-resolved single spin-orbital entropies.

    A single spin-orbital is a 2-state mode (occupied / empty). For a state with fixed
    particle number its reduced density matrix is diagonal with eigenvalues
    ``{n_sigma, 1 - n_sigma}``, so the entropy is the binary entropy of the occupation
    and the diagonal of the 1-RDM is enough.

    By subadditivity, the spin-summed entropy of :func:`spatial_orbital_entropies` is at
    most ``S_alpha + S_beta``, with equality only when the two spin modes of an orbital
    are uncorrelated.

    Args:
        rdm1 (np.ndarray): Spin-resolved 1-RDM, ``(2, ncas, ncas)`` (alpha, beta).

    Returns:
        entropies (np.ndarray): Spin-orbital entropies, ``(2, ncas)``: row 0 is alpha,
            row 1 is beta.
    """
    n: np.ndarray = np.clip(np.diagonal(rdm1, axis1=1, axis2=2), 0.0, 1.0)
    return _von_neumann(np.stack([n, 1.0 - n]))


@dataclass(frozen=True, eq=False)
class DMRGResult:
    """What every DMRG backend returns, in the orbital order of the mean-field object.

    Args:
        energy (float):
            Ground-state energy, with the core and the nuclear repulsion.
        rdm1 (np.ndarray):
            Spin-resolved 1-RDM of the active space, ``(2, ncas, ncas)``: alpha, beta.
        double_occupancies (np.ndarray or None):
            Probability that each orbital is doubly occupied, ``(ncas,)``. ``None`` if the
            backend didn't compute them, for a run that asks for spin-resolved entropies.
    """

    energy: float
    rdm1: np.ndarray
    double_occupancies: np.ndarray | None

    def entropies(self, *, spin_resolved: bool = False) -> np.ndarray:
        """Compute the single-orbital entropies of the active space.

        Args:
            spin_resolved (bool): If ``True``, one entropy per spin orbital instead of
                one per spatial orbital.

        Returns:
            entropies (np.ndarray): ``(ncas,)``, or ``(2, ncas)`` (alpha, beta) if
                *spin_resolved* is ``True``.

        Raises:
            ValueError: If the spin-summed entropies need double occupancies that the
                result doesn't have.
        """
        if spin_resolved:
            return spin_orbital_entropies(self.rdm1)
        if self.double_occupancies is None:
            raise ValueError(
                "No double occupancies, which the spin-summed entropies need: run the "
                "DMRG with DMRGConfig(spin_soe='summed')."
            )
        return spatial_orbital_entropies(self.rdm1, self.double_occupancies)
