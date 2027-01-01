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

"""Real runs of the exa-dmrg backend, against PySCF FCI.

They need the ``exa`` extra and an MPI library, and skip themselves without them, except in
the CI test group ``exa``, which installs both.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from pyscf import gto, mcscf, scf

from aegiss.active_space import select_aegiss
from aegiss.config_dataclasses import (
    DMRGConfig,
    EntropyConfig,
    OutputConfig,
    ProjectionConfig,
)
from aegiss.wavefunction import DMRGResult, solve_dmrg
from aegiss.wavefunction.dmrg_exa import _load_exa_dmrg

try:
    _load_exa_dmrg()
except ImportError as exc:
    if os.environ.get("TEST_GROUP") == "exa":
        raise
    pytest.skip(str(exc), allow_module_level=True)

_WATER = "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587"


@pytest.fixture(autouse=True)
def _settings(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SCRATCH_DIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("OMP_NUM_THREADS", "2")


def _water(reference: type[scf.hf.SCF], charge: int = 0) -> scf.hf.SCF:
    mol = gto.M(atom=_WATER, basis="sto-3g", charge=charge, spin=charge, verbose=0)
    return reference(mol).run(conv_tol=1e-12)


def _triplet_oxygen() -> scf.hf.SCF:
    mol = gto.M(atom="O 0 0 0; O 0 0 1.4", basis="sto-3g", spin=2, verbose=0)
    return scf.ROHF(mol).run(conv_tol=1e-11)


def _broken_symmetry_n2(charge: int) -> scf.hf.SCF:
    """The references whose active space once trapped block2 in a local minimum."""
    mol = gto.M(
        atom="N 0 0 0; N 0 0 2.1",
        basis="cc-pvdz",
        charge=charge,
        spin=charge,
        verbose=0,
    )
    mf = scf.UHF(mol).run()
    return mf.run(mf.make_rdm1(mf.stability()[0], mf.mo_occ))


def _fci(mf: scf.hf.SCF, ncas: int, nelecas: tuple[int, int]) -> DMRGResult:
    """Solve the active space with FCI, for the ``M_S = S`` state."""
    casci = mcscf.UCASCI if isinstance(mf, scf.uhf.UHF) else mcscf.CASCI
    mc = casci(mf, ncas, nelecas)
    mc.verbose = 0
    mc.fcisolver.conv_tol = 1e-12
    energy = mc.kernel()[0]
    rdm1, (_, rdm2_ab, _) = mc.fcisolver.make_rdm12s(mc.ci, ncas, nelecas)
    return DMRGResult(energy, np.array(rdm1), np.einsum("iiii->i", rdm2_ab))


_CASES = {
    "rhf": (lambda: _water(scf.RHF), 5, (3, 3), ("SZ", "SU2")),
    "rohf-triplet": (_triplet_oxygen, 6, (5, 3), ("SZ", "SU2")),
    "uhf-doublet": (lambda: _water(scf.UHF, 1), 5, (3, 2), ("SZ",)),
    "n2-trap": (lambda: _broken_symmetry_n2(0), 6, (3, 3), ("SZ",)),
    "n2-cation-trap": (lambda: _broken_symmetry_n2(1), 6, (3, 2), ("SZ",)),
}


@pytest.mark.parametrize("reorder", ["noreorder", "fiedler"])
@pytest.mark.parametrize(
    ("case", "symm_type"),
    [(name, symm) for name, (*_, symms) in _CASES.items() for symm in symms],
)
def test_energy_and_entropies_against_fci(case, symm_type, reorder) -> None:
    build, ncas, nelecas, _ = _CASES[case]
    mf = build()
    fci = _fci(mf, ncas, nelecas)

    result = solve_dmrg(
        mf,
        DMRGConfig(
            ncas=ncas,
            nelecas=nelecas,
            max_bond_dim=100,
            symm_type=symm_type,
            reorder=reorder,
            spin_soe="summed",
            backend="exa",
        ),
    )

    assert result.energy == pytest.approx(fci.energy, abs=1e-8)
    # an open shell has the entropies of the M_S = S state with SU2 too
    np.testing.assert_allclose(result.entropies(), fci.entropies(), atol=1e-5)
    np.testing.assert_allclose(
        result.entropies(spin_resolved=True),
        fci.entropies(spin_resolved=True),
        atol=1e-5,
    )


@pytest.mark.parametrize("charge", [0, 1], ids=["rhf", "uhf"])
def test_select_aegiss_matches_block2(charge, tmp_path) -> None:
    mf = _water(scf.UHF if charge else scf.RHF, charge)
    selections = [
        select_aegiss(
            mf.mol,
            mf,
            DMRGConfig(
                ncas=5, nelecas=(3, 3 - charge), max_bond_dim=100, backend=backend
            ),
            EntropyConfig(fraction=0.1),
            ProjectionConfig(ao_labels=["O 2p", "H 1s"]),
            OutputConfig(saving_folder=str(tmp_path), save_orb=False),
            return_entropies=True,
        )
        for backend in ("block2", "exa")
    ]
    (active, entropies), (exa_active, exa_entropies) = selections
    np.testing.assert_allclose(exa_entropies, entropies, atol=1e-5)
    np.testing.assert_equal(exa_active, active)


_TWO_RANKS = f"""
from mpi4py import MPI
from pyscf import gto, scf
from aegiss.active_space import select_aegiss
from aegiss.config_dataclasses import *

comm = MPI.COMM_WORLD
mol = gto.M(atom={_WATER!r}, basis="sto-3g", verbose=0)
mf = scf.RHF(mol).run()
active, entropies = select_aegiss(
    mol, mf,
    DMRGConfig(ncas=5, nelecas=6, max_bond_dim=100, backend="exa"),
    EntropyConfig(fraction=0.1),
    ProjectionConfig(ao_labels=["O 2p", "H 1s"]),
    OutputConfig(saving_folder=f"rank{{comm.rank}}", save_orb=False, save_entropies=True),
    return_entropies=True,
)
results = comm.gather((active.tolist(), entropies.tolist()))
if comm.rank == 0:
    assert comm.size == 2
    assert results[0] == results[1], results
"""


def test_two_ranks_agree_and_one_writes(tmp_path) -> None:
    mpiexec = shutil.which("mpiexec")
    if mpiexec is None:
        pytest.skip("no mpiexec")
    script = tmp_path / "run.py"
    script.write_text(_TWO_RANKS)
    # -m mpi4py aborts both ranks when one of them fails, instead of leaving the other waiting
    run = subprocess.run(  # noqa: S603
        [mpiexec, "-n", "2", sys.executable, "-m", "mpi4py", str(script)],
        cwd=tmp_path,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert [p.parent.name for p in tmp_path.rglob("*_entropies.npy")] == ["rank0"]
