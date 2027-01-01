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

"""Tests for aegiss.wavefunction.entropies."""

from __future__ import annotations

import numpy as np
import pytest

from aegiss.wavefunction.entropies import (
    DMRGResult,
    spatial_orbital_entropies,
    spin_orbital_entropies,
)


def _rdm1(n_alpha: float, n_beta: float, ncas: int = 1) -> np.ndarray:
    return np.stack([n_alpha * np.eye(ncas), n_beta * np.eye(ncas)])


class TestSpatialOrbitalEntropies:
    """Spin-summed entropies against hand-computed ones."""

    @pytest.mark.parametrize(
        ("n_alpha", "n_beta", "d"),
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 1.0)],
        ids=["empty", "alpha", "beta", "double"],
    )
    def test_pure_occupation_has_no_entropy(self, n_alpha, n_beta, d) -> None:
        entropies = spatial_orbital_entropies(_rdm1(n_alpha, n_beta), np.array([d]))
        assert entropies[0] == pytest.approx(0.0)

    def test_equal_weights_give_log4(self) -> None:
        entropies = spatial_orbital_entropies(_rdm1(0.5, 0.5), np.array([0.25]))
        assert entropies[0] == pytest.approx(np.log(4.0))

    def test_open_shell_weights(self) -> None:
        # empty 0.1, alpha 0.6, beta 0.1, double 0.2
        entropies = spatial_orbital_entropies(_rdm1(0.8, 0.3), np.array([0.2]))
        w = np.array([0.1, 0.6, 0.1, 0.2])
        assert entropies[0] == pytest.approx(-np.dot(w, np.log(w)))

    def test_tiny_negative_eigenvalue_is_ignored(self) -> None:
        entropies = spatial_orbital_entropies(_rdm1(1.0, 1.0), np.array([1.0 + 1e-12]))
        assert np.isfinite(entropies).all()

    def test_shape(self) -> None:
        entropies = spatial_orbital_entropies(_rdm1(0.5, 0.5, 4), np.full(4, 0.25))
        assert entropies.shape == (4,)


class TestSpinOrbitalEntropies:
    """Per-spin entropy = binary entropy of the occupation."""

    def test_shape_is_two_by_ncas(self) -> None:
        assert spin_orbital_entropies(_rdm1(0.5, 0.5, 4)).shape == (2, 4)

    def test_empty_and_full_spin_orbitals_are_zero(self) -> None:
        np.testing.assert_allclose(spin_orbital_entropies(_rdm1(1.0, 0.0)), 0.0)

    def test_alpha_and_beta_are_independent(self) -> None:
        entropies = spin_orbital_entropies(_rdm1(0.5, 1.0))
        np.testing.assert_allclose(entropies, [[np.log(2.0)], [0.0]])

    def test_occupation_outside_the_unit_interval_is_clipped(self) -> None:
        np.testing.assert_allclose(
            spin_orbital_entropies(_rdm1(1.0 + 1e-10, -1e-10)), 0.0
        )

    def test_subadditive_vs_spin_summed(self) -> None:
        rdm1 = _rdm1(0.6, 0.3)
        summed = spatial_orbital_entropies(rdm1, np.array([0.25]))
        assert summed[0] < spin_orbital_entropies(rdm1).sum()


class TestDMRGResult:
    _RESULT = DMRGResult(-1.0, _rdm1(0.5, 0.5, 2), np.full(2, 0.25))

    def test_spin_summed_by_default(self) -> None:
        np.testing.assert_allclose(self._RESULT.entropies(), np.full(2, np.log(4.0)))

    def test_spin_resolved(self) -> None:
        np.testing.assert_allclose(
            self._RESULT.entropies(spin_resolved=True), np.full((2, 2), np.log(2.0))
        )

    def test_spin_summed_without_double_occupancies_raises(self) -> None:
        result = DMRGResult(-1.0, _rdm1(0.5, 0.5, 2), None)
        assert result.entropies(spin_resolved=True).shape == (2, 2)
        with pytest.raises(ValueError, match="No double occupancies"):
            result.entropies()
