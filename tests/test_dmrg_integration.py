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

"""End-to-end DMRG regression tests (require a working ``block2main``).

These guard the local-minimum trap that the bare ``hf_occ integral`` (random)
MPS init falls into on near-degenerate / multireference active spaces. The
aufbau ``hf_occ`` warmup + ``full_fci_space`` now written by ``_write_input``
must recover the exact CASCI ground state on cases that previously got stuck
~0.04-0.14 Ha too high.

``test_energy_and_entropies_are_pinned`` compares a whole run with stored numbers.

Each trap case runs a real UHF + stability search + DMRG, in about a second. These are
the only tests that spawn a real ``block2main`` subprocess: the rest of the suite
mocks it. Skipped automatically when pyscf/block2main are unavailable.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyscf")

from pyscf import gto, mcscf, scf

from aegiss.config_dataclasses import DMRGConfig
from aegiss.wavefunction import DMRGResult, run_dmrg_subprocess, solve_dmrg


def _has_block2main() -> bool:
    if shutil.which("block2main") is not None:
        return True
    return (Path(sys.executable).parent / "block2main").exists()


pytestmark = pytest.mark.skipif(
    not _has_block2main(), reason="block2main not available"
)


def _broken_symmetry_uhf(atom: str, spin: int, charge: int = 0):
    """Converge UHF, then follow the internal instability to the broken-symmetry
    (multireference) solution."""
    mol = gto.M(
        atom=atom, basis="cc-pvdz", spin=spin, charge=charge, symmetry=False, verbose=0
    )
    mf = scf.UHF(mol).run()
    mo = mf.stability()[0]
    return mf.run(mf.make_rdm1(mo, mf.mo_occ))


@pytest.mark.parametrize("reorder", ["noreorder", "fiedler"])
@pytest.mark.parametrize(
    ("label", "atom", "spin", "charge", "ncas", "nelecas"),
    [
        # closed-shell singlet: stuck at -108.637 (+0.139 Ha) with the old init
        ("N2_singlet_BS", "N 0 0 0; N 0 0 2.1", 0, 0, 6, (3, 3)),
        # open-shell doublet: stuck at -108.247 (+0.036 Ha) with the old init
        ("N2cat_doublet_BS", "N 0 0 0; N 0 0 2.1", 1, 1, 6, (3, 2)),
    ],
)
def test_uhf_dmrg_recovers_exact_casci_on_trap(
    label, atom, spin, charge, ncas, nelecas, reorder, monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("SCRATCH_DIR", str(tmp_path))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # deterministic

    mf = _broken_symmetry_uhf(atom, spin, charge)
    e_exact = mcscf.UCASCI(mf, ncas, nelecas).kernel()[0]

    energy, _ = run_dmrg_subprocess(
        mf,
        ncas=ncas,
        nelecas=nelecas,
        max_bond_dim=100,
        symm_type="SZ",
        unrestricted=True,
        get_qmi=False,
        reorder=reorder,
    )
    # 6-orbital CAS at bond dim 100 is FCI-exact; the only way to miss the exact
    # energy is the init trap this test guards against. The occ warmup must
    # recover it under both orbital orderings.
    assert energy == pytest.approx(e_exact, abs=1e-5), (
        f"{label}/{reorder}: DMRG {energy:.8f} != exact CASCI {e_exact:.8f} "
        f"(diff {energy - e_exact:+.2e}) — init trap regression"
    )


_WATER = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"
# (symm_type, charge, nelecas) -> energy, spin-summed and spin-resolved entropies, from
# the code before the entropies were separated from the block2 run
_PINNED = {
    ("SZ", 0, (3, 3)): (
        -74.99689390,
        [0.0930160, 0.0779399, 0.0075459, 0.0808021, 0.0950754],
        [[0.0617594, 0.0461200, 0.0075459, 0.0486257, 0.0636568]] * 2,
    ),
    ("SU2", 0, (3, 3)): (
        -74.99689390,
        [0.0930160, 0.0779401, 0.0075459, 0.0808022, 0.0950754],
        [[0.0617594, 0.0461201, 0.0075459, 0.0486258, 0.0636569]] * 2,
    ),
    ("SZ", 1, (3, 2)): (
        -74.67898036,
        [0.0702159, 0.0306791, 0.0323257, 0.0441446, 0.0696777],
        [
            [0.0463862, 0.0061573, 0.0261694, 0.0268633, 0.0493797],
            [0.0508988, 0.0245219, 0.0061573, 0.0251344, 0.0467961],
        ],
    ),
}


@pytest.mark.parametrize("case", _PINNED, ids=["rhf-sz", "rhf-su2", "uhf-sz"])
def test_energy_and_entropies_are_pinned(
    case: tuple[str, int, tuple[int, int]], monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("SCRATCH_DIR", str(tmp_path))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    symm_type, charge, nelecas = case
    energy, summed, resolved = _PINNED[case]
    mol = gto.M(atom=_WATER, basis="sto-3g", charge=charge, spin=charge, verbose=0)
    mf = (scf.UHF if charge else scf.RHF)(mol).run(conv_tol=1e-12)

    result = solve_dmrg(
        mf,
        DMRGConfig(ncas=5, nelecas=nelecas, max_bond_dim=100, symm_type=symm_type),
    )

    assert result.energy == pytest.approx(energy, abs=1e-7)
    np.testing.assert_allclose(result.entropies(), summed, atol=1e-5)
    np.testing.assert_allclose(
        result.entropies(spin_resolved=True), resolved, atol=1e-5
    )


def _fci_result(mf: scf.hf.SCF, ncas: int, nelecas: tuple[int, int]) -> DMRGResult:
    """Solve the active space with FCI, for the ``M_S = S`` state."""
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.verbose = 0
    mc.fcisolver.conv_tol = 1e-12
    energy = mc.kernel()[0]
    rdm1, (_, rdm2_ab, _) = mc.fcisolver.make_rdm12s(mc.ci, ncas, nelecas)
    return DMRGResult(energy, np.array(rdm1), np.einsum("iiii->i", rdm2_ab))


def test_open_shell_entropies_against_fci(monkeypatch, tmp_path) -> None:
    """SZ gives the entropies of the ``M_S = S`` state, SU2 those of the average."""
    monkeypatch.setenv("SCRATCH_DIR", str(tmp_path))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    ncas, nelecas = 6, (5, 3)
    mol = gto.M(atom="O 0 0 0; O 0 0 1.4", basis="sto-3g", spin=2, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-11)
    fci = _fci_result(mf, ncas, nelecas)
    average = np.broadcast_to(fci.rdm1.mean(axis=0), fci.rdm1.shape)
    # the double occupancy is the same for every state of the multiplet
    multiplet = DMRGResult(fci.energy, average, fci.double_occupancies)

    sz, su2 = (
        solve_dmrg(
            mf,
            DMRGConfig(
                ncas=ncas, nelecas=nelecas, max_bond_dim=200, symm_type=symm_type
            ),
        )
        for symm_type in ("SZ", "SU2")
    )

    assert sz.energy == pytest.approx(fci.energy, abs=1e-8)
    assert su2.energy == pytest.approx(fci.energy, abs=1e-8)
    np.testing.assert_allclose(sz.entropies(), fci.entropies(), atol=1e-5)
    np.testing.assert_allclose(su2.entropies(), multiplet.entropies(), atol=1e-5)
    # the two conventions do differ here
    assert np.abs(su2.entropies() - sz.entropies()).max() > 0.1
