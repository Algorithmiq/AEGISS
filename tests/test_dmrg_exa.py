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

"""Tests for aegiss.wavefunction.dmrg_exa, with a stand-in for exa-dmrg."""

from __future__ import annotations

import logging
import sys
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from pyscf import gto, scf

from aegiss.config_dataclasses import DMRGConfig
from aegiss.wavefunction.dmrg_exa import solve_exa

_NCAS = 2


@pytest.fixture
def session() -> MagicMock:
    """A solved ``exa_dmrg.Dmrg`` session of a (2, 2) active space."""
    session = MagicMock()
    session.compute.return_value = (-1.5, 1e-9)
    session.converged.return_value = True
    session.make_rdm1.return_value = (np.diag([0.9, 0.1]), np.diag([0.8, 0.2]))
    dm2ab = np.zeros((_NCAS,) * 4)
    dm2ab[0, 0, 0, 0], dm2ab[1, 1, 1, 1] = 0.75, 0.05
    session.make_rdm2.return_value = (np.zeros_like(dm2ab), dm2ab, None)
    return session


@pytest.fixture
def exa_dmrg(session, monkeypatch, tmp_path) -> MagicMock:
    """Replace the package, which isn't installed in every test environment."""
    package = MagicMock(__version__="0.1.0b11")
    package.Dmrg.return_value = session
    package.gpu_device_count.return_value = 0
    monkeypatch.setitem(sys.modules, "exa_dmrg", package)
    monkeypatch.setenv("SCRATCH_DIR", str(tmp_path / "scratch"))
    return package


@pytest.fixture(scope="module")
def h2_rhf() -> scf.hf.RHF:
    return scf.RHF(gto.M(atom="H 0 0 0; H 0 0 0.9", basis="sto-3g", verbose=0)).run()


@pytest.fixture(scope="module")
def h2_uhf() -> scf.uhf.UHF:
    return scf.UHF(gto.M(atom="H 0 0 0; H 0 0 0.9", basis="sto-3g", verbose=0)).run()


def _config(**kwargs: Any) -> DMRGConfig:
    return DMRGConfig(**{"ncas": _NCAS, "nelecas": 2, "backend": "exa", **kwargs})


class TestResult:
    @pytest.mark.usefixtures("exa_dmrg")
    def test_energy_density_matrices_and_double_occupancies(self, h2_rhf) -> None:
        result = solve_exa(h2_rhf, _config())
        assert result.energy == -1.5
        np.testing.assert_allclose(result.rdm1[0], np.diag([0.9, 0.1]))
        np.testing.assert_allclose(result.rdm1[1], np.diag([0.8, 0.2]))
        np.testing.assert_allclose(result.double_occupancies, [0.75, 0.05])

    @pytest.mark.usefixtures("exa_dmrg")
    def test_no_2rdm_for_spin_resolved_entropies(self, session, h2_rhf) -> None:
        result = solve_exa(h2_rhf, _config(spin_soe="resolved"))
        assert result.double_occupancies is None
        session.make_rdm2.assert_not_called()
        assert result.entropies(spin_resolved=True).shape == (2, _NCAS)


class TestSession:
    """What the ``Dmrg`` constructor and ``compute`` are given."""

    def test_restricted(self, exa_dmrg, session, monkeypatch, tmp_path, h2_rhf) -> None:
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        solve_exa(h2_rhf, _config(max_bond_dim=200, conv_tol=1e-6))
        args, kwargs = exa_dmrg.Dmrg.call_args
        assert [np.shape(a) for a in args[:2]] == [(_NCAS,) * 2, (_NCAS,) * 4]
        assert args[3:] == (2, 0)
        assert kwargs == {
            "gpu": False,
            "gpu_device": "auto",
            "sym": "u1",
            "reorder": "off",
            "n_threads": 3,
            "scratch_dir": str(tmp_path / "scratch"),
            "profiling": 0,
        }
        assert (tmp_path / "scratch").is_dir()
        session.compute.assert_called_once_with(max_bond=200, n_sweeps=30, e_conv=1e-6)

    def test_unrestricted_blocks(self, exa_dmrg, h2_uhf) -> None:
        solve_exa(h2_uhf, _config())
        args, _ = exa_dmrg.Dmrg.call_args
        shapes = [np.shape(a) for a in args[:5]]
        assert shapes == [(_NCAS,) * 2] * 2 + [(_NCAS,) * 4] * 3
        assert args[6:] == (2, 0)

    def test_options(self, exa_dmrg, h2_rhf) -> None:
        solve_exa(
            h2_rhf,
            _config(nelecas=(2, 0), symm_type="SU2", reorder="fiedler", verbosity=9),
        )
        args, kwargs = exa_dmrg.Dmrg.call_args
        assert args[3:] == (2, 2)
        assert (kwargs["sym"], kwargs["reorder"]) == ("su2", "fiedler")
        assert kwargs["profiling"] == 3

    def test_orbitals_are_synchronized_between_ranks(self, exa_dmrg, h2_rhf) -> None:
        solve_exa(h2_rhf, _config())
        exa_dmrg.sync_orbitals.assert_called_once_with(h2_rhf)

    @pytest.mark.usefixtures("exa_dmrg")
    def test_cleanup_after_a_failure(self, session, h2_rhf) -> None:
        session.compute.side_effect = RuntimeError("out of memory")
        with pytest.raises(RuntimeError, match="out of memory"):
            solve_exa(h2_rhf, _config())
        session.cleanup.assert_called_once_with()

    @pytest.mark.usefixtures("exa_dmrg")
    @pytest.mark.parametrize("converged", [True, False])
    def test_warns_when_not_converged(self, session, caplog, h2_rhf, converged) -> None:
        session.converged.return_value = converged
        with caplog.at_level(logging.WARNING):
            solve_exa(h2_rhf, _config())
        assert ("didn't converge" in caplog.text) is not converged


class TestErrors:
    @pytest.mark.usefixtures("exa_dmrg")
    def test_unrestricted_su2(self, h2_uhf) -> None:
        with pytest.raises(ValueError, match="require symm_type='SZ'"):
            solve_exa(h2_uhf, _config(symm_type="SU2"))

    def test_gpu_without_a_gpu(self, exa_dmrg, h2_rhf) -> None:
        with pytest.raises(RuntimeError, match="sees no GPU"):
            solve_exa(h2_rhf, _config(device="gpu"))
        exa_dmrg.Dmrg.assert_not_called()

    def test_gpu(self, exa_dmrg, h2_rhf) -> None:
        exa_dmrg.gpu_device_count.return_value = 1
        solve_exa(h2_rhf, _config(device="gpu"))
        assert exa_dmrg.Dmrg.call_args.kwargs["gpu"] is True

    def test_missing_package(self, monkeypatch, h2_rhf) -> None:
        # None makes the import fail as if the package were missing
        monkeypatch.setitem(sys.modules, "exa_dmrg", None)
        with pytest.raises(ImportError, match=r"aegiss\[exa\]"):
            solve_exa(h2_rhf, _config())

    def test_old_package(self, exa_dmrg, h2_rhf) -> None:
        exa_dmrg.__version__ = "0.1.0b3"
        with pytest.raises(ImportError, match=r"0\.1\.0b11 or newer, found 0\.1\.0b3"):
            solve_exa(h2_rhf, _config())

    def test_engine_that_cannot_be_loaded(self, monkeypatch, h2_rhf) -> None:
        class Package(ModuleType):
            __version__ = "0.1.0b11"

            def __getattr__(self, name: str) -> Any:
                raise ImportError("no MPI library")

        monkeypatch.setitem(sys.modules, "exa_dmrg", Package("exa_dmrg"))
        with pytest.raises(ImportError, match=r"no MPI library.*needs an MPI library"):
            solve_exa(h2_rhf, _config())
