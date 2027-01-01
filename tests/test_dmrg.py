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

"""Tests for aegiss.wavefunction.dmrg."""

from __future__ import annotations

from unittest.mock import patch

from aegiss.config_dataclasses import DMRGConfig
from aegiss.wavefunction.dmrg import solve_dmrg


def test_forwards_the_configuration_to_block2() -> None:
    mf = object()
    config = DMRGConfig(
        ncas=6,
        nelecas=(4, 3),
        max_bond_dim=200,
        verbosity=2,
        unrestricted=True,
        reorder="fiedler",
    )
    with patch("aegiss.wavefunction.dmrg.solve_block2") as solve:
        result = solve_dmrg(mf, config)
    solve.assert_called_once_with(
        mf,
        ncas=6,
        nelecas=(4, 3),
        max_bond_dim=200,
        symm_type="SZ",
        verbosity=2,
        unrestricted=True,
        reorder="fiedler",
    )
    assert result is solve.return_value


def test_exa_backend() -> None:
    mf = object()
    config = DMRGConfig(ncas=6, nelecas=6, backend="exa")
    with patch("aegiss.wavefunction.dmrg.solve_exa") as solve:
        result = solve_dmrg(mf, config)
    solve.assert_called_once_with(mf, config)
    assert result is solve.return_value
