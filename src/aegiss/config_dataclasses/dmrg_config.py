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

"""DMRG configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from aegiss.utils.orbital_indices import resolve_nelecas


@dataclass(frozen=True)
class DMRGConfig:
    """Configuration dataclass for DMRG calculations.

    Args:
        ncas (int):
            Number of active orbitals for the DMRG calculation.
        nelecas (int or tuple[int, int]):
            Number of active electrons, either as a total count or an explicit
            ``(nalpha, nbeta)`` pair (same convention as PySCF's CASCI).
        max_bond_dim (int, default 500):
            Target DMRG bond dimension (must be a positive multiple of 4).
            With block2, the sweep schedule starts at ``max_bond_dim // 2`` and ramps up
            to ``max_bond_dim``; with exa-dmrg, every sweep runs at ``max_bond_dim``.
        symm_type ({'SZ', 'SU2'}, default 'SZ'):
            Spin symmetry of the DMRG. Both give spin-summed single-orbital
            entropies; ``'SU2'`` is spin-adapted and faster. ``'SZ'`` is required
            for ``spin_soe='resolved'`` and for unrestricted (UHF) integrals.
            For open shells (``nalpha != nbeta``) the entropies are defined for the
            high-spin state, ``M_S = S``, as in FCI. exa-dmrg gives them for both
            symmetries, block2 only for ``'SZ'``: its ``'SU2'`` averages over the states
            of the multiplet, which raises the entropy of singly occupied orbitals, so
            the screening can select others; a warning is logged. Energies and
            closed-shell entropies are the same for both.
        verbosity (int, default 0):
            Verbosity of the solver's own output. block2 prints it for any value above 0;
            exa-dmrg has levels 1 to 3, from a summary per sweep to debugging output.
        unrestricted (bool or None, default None):
            Whether to use unrestricted (UHF) integrals. ``None`` autodetects from
            the mean-field type (``isinstance(mf, scf.uhf.UHF)``); pass ``True``/
            ``False`` to override. UHF requires ``symm_type='SZ'``.
        reorder ({'noreorder', 'fiedler'}, default 'noreorder'):
            Orbital ordering along the DMRG chain. ``'noreorder'`` keeps the order of
            the mean-field orbitals, and enables ``full_fci_space`` in block2;
            ``'fiedler'`` reorders by the Fiedler vector. The entropies come back in the
            order of the mean-field orbitals either way.
        spin_soe ({'auto', 'summed', 'resolved'}, default 'auto'):
            Whether single-orbital entropies (and the selection built on them) are
            spin-summed or spin-resolved. ``'summed'`` uses the 4-state spatial
            entropy, so both spin channels share one entropy window; for a UHF
            reference the AO projection still returns a split ``{'alpha', 'beta'}``
            active space. ``'resolved'`` uses the
            per-spin-orbital entropies ``H(n_alpha)`` / ``H(n_beta)`` and screens the
            alpha and beta channels independently, yielding a split
            ``{'alpha', 'beta'}`` active space. ``'auto'`` picks ``'resolved'`` when
            the target is spin-polarised (``nalpha != nbeta``) and ``symm_type='SZ'``,
            else ``'summed'``. ``'resolved'`` requires ``symm_type='SZ'`` (the
            spin-resolved 1-PDM is only available without spin adaptation).
        backend ({'block2', 'exa'}, default 'block2'):
            The DMRG program. ``'block2'`` runs ``block2main`` as a subprocess.
            ``'exa'`` runs exa-dmrg in the current process; it needs one of the extras
            ``exa``, ``exa-cu12`` and ``exa-cu13``, and an MPI library.
        device ({'cpu', 'gpu'}, default 'cpu'):
            Where exa-dmrg runs. ``'gpu'`` needs the extra ``exa-cu12`` or ``exa-cu13``
            and an NVIDIA GPU. block2 runs on the CPU only.
        conv_tol (float, default 1e-8):
            exa-dmrg stops when the energy changes by less than this, in Hartree, and
            warns when 30 sweeps don't reach it. block2 follows its own fixed schedule
            and ignores it.
    """

    ncas: int
    nelecas: int | tuple[int, int]
    max_bond_dim: int = 500
    symm_type: Literal["SZ", "SU2"] = "SZ"
    verbosity: int = 0
    unrestricted: bool | None = None
    reorder: Literal["noreorder", "fiedler"] = "noreorder"
    spin_soe: Literal["auto", "summed", "resolved"] = "auto"
    backend: Literal["block2", "exa"] = "block2"
    device: Literal["cpu", "gpu"] = "cpu"
    conv_tol: float = 1e-8

    def __post_init__(self) -> None:
        """Validate the configuration parameters.

        Raises:
            ValueError: If any of the parameters are out of their expected ranges or have invalid values.
        """
        self._validate_cas()
        self._validate_solver()
        self._validate_backend()

    def _validate_cas(self) -> None:
        """Validate the active-space size and electron count."""
        if self.ncas <= 0:
            raise ValueError(
                f"DMRGConfig: Number of active orbitals (`ncas`) must be positive, got {self.ncas}."
            )
        if isinstance(self.nelecas, tuple) and len(self.nelecas) != 2:
            raise ValueError(
                "DMRGConfig: `nelecas` tuple must have exactly two elements (nalpha, nbeta)."
            )
        if isinstance(self.nelecas, int) and self.nelecas <= 0:
            raise ValueError(
                f"DMRGConfig: Number of active electrons (`nelecas`) must be positive, got {self.nelecas}."
            )
        nalpha, nbeta = resolve_nelecas(self.nelecas)
        if nalpha < nbeta or nbeta < 0:
            raise ValueError(
                f"DMRGConfig: `nelecas` must satisfy nalpha >= nbeta >= 0, got {self.nelecas}."
            )

    def _validate_solver(self) -> None:
        """Validate the bond dimension, symmetry, verbosity, and ordering options."""
        if self.max_bond_dim <= 0:
            raise ValueError(
                f"DMRGConfig: Target bond dimension (`max_bond_dim`) must be positive, got {self.max_bond_dim}."
            )
        if self.max_bond_dim % 4 != 0:
            raise ValueError(
                f"DMRGConfig: `max_bond_dim` must be a multiple of 4, got {self.max_bond_dim}."
            )
        if self.symm_type not in ("SZ", "SU2"):
            raise ValueError(
                f"DMRGConfig: Invalid symmetry type (`symm_type`) {self.symm_type!r}. Must be 'SZ' or 'SU2'."
            )
        if self.verbosity < 0:
            raise ValueError(
                f"DMRGConfig: `verbosity` must be non-negative, got {self.verbosity}."
            )
        if self.reorder not in ("noreorder", "fiedler"):
            raise ValueError(
                f"DMRGConfig: Invalid reorder {self.reorder!r}. "
                "Must be 'noreorder' or 'fiedler'."
            )
        if self.unrestricted is True and self.symm_type != "SZ":
            raise ValueError(
                "DMRGConfig: `unrestricted=True` requires `symm_type='SZ'`, "
                f"got {self.symm_type!r}."
            )
        if self.spin_soe not in ("auto", "summed", "resolved"):
            raise ValueError(
                f"DMRGConfig: Invalid spin_soe {self.spin_soe!r}. "
                "Must be 'auto', 'summed', or 'resolved'."
            )
        if self.spin_soe == "resolved" and self.symm_type != "SZ":
            raise ValueError(
                "DMRGConfig: `spin_soe='resolved'` requires `symm_type='SZ'`, "
                f"got {self.symm_type!r} (the spin-resolved 1-PDM is only "
                "available without spin adaptation)."
            )

    def _validate_backend(self) -> None:
        """Validate the choice of the DMRG program and its own options."""
        if self.backend not in ("block2", "exa"):
            raise ValueError(
                f"DMRGConfig: Invalid backend {self.backend!r}. Must be 'block2' or 'exa'."
            )
        if self.device not in ("cpu", "gpu"):
            raise ValueError(
                f"DMRGConfig: Invalid device {self.device!r}. Must be 'cpu' or 'gpu'."
            )
        if self.device == "gpu" and self.backend != "exa":
            raise ValueError(
                "DMRGConfig: `device='gpu'` requires `backend='exa'`, "
                f"got {self.backend!r}."
            )
        if not self.conv_tol > 0:
            raise ValueError(
                f"DMRGConfig: `conv_tol` must be positive, got {self.conv_tol}."
            )

    def spin_resolved(self) -> bool:
        """Resolve *spin_soe* to a concrete spin-resolved / spin-summed choice.

        ``'auto'`` selects spin-resolved only for a spin-polarised target
        (``nalpha != nbeta``) computed with ``symm_type='SZ'``; otherwise the
        spin-summed spatial entropy is used.

        Returns:
            spin_resolved (bool): ``True`` if the single-orbital entropies
                should be spin-resolved.
        """
        if self.spin_soe == "resolved":
            return True
        if self.spin_soe == "summed":
            return False
        nalpha, nbeta = resolve_nelecas(self.nelecas)
        return nalpha != nbeta and self.symm_type == "SZ"
