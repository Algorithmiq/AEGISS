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

"""Tests for config dataclass validation."""

from __future__ import annotations

import pytest

from aegiss.config_dataclasses import (
    DMRGConfig,
    EntropyConfig,
    OutputConfig,
    ProjectionConfig,
)


class TestDMRGConfig:
    def test_valid_config(self) -> None:
        cfg = DMRGConfig(ncas=4, nelecas=4)
        assert cfg.ncas == 4
        assert cfg.nelecas == 4
        assert cfg.max_bond_dim == 500
        assert cfg.symm_type == "SZ"
        assert cfg.verbosity == 0
        assert cfg.unrestricted is None
        assert cfg.reorder == "noreorder"
        assert cfg.spin_soe == "auto"

    def test_spin_soe_auto_summed_for_closed_shell(self) -> None:
        # nalpha == nbeta -> spin-summed
        assert DMRGConfig(ncas=4, nelecas=(2, 2)).spin_resolved() is False

    def test_spin_soe_auto_resolved_for_spin_polarised(self) -> None:
        # nalpha != nbeta with SZ -> spin-resolved
        assert DMRGConfig(ncas=4, nelecas=(3, 2)).spin_resolved() is True

    def test_spin_soe_auto_stays_summed_for_su2(self) -> None:
        # spin-resolved 1-PDM needs SZ; auto must not pick resolved under SU2
        cfg = DMRGConfig(ncas=4, nelecas=(3, 2), symm_type="SU2")
        assert cfg.spin_resolved() is False

    def test_spin_soe_force_summed(self) -> None:
        cfg = DMRGConfig(ncas=4, nelecas=(3, 2), spin_soe="summed")
        assert cfg.spin_resolved() is False

    def test_spin_soe_force_resolved(self) -> None:
        cfg = DMRGConfig(ncas=4, nelecas=(2, 2), spin_soe="resolved")
        assert cfg.spin_resolved() is True

    def test_spin_soe_resolved_with_su2_raises(self) -> None:
        with pytest.raises(ValueError, match="spin_soe='resolved'"):
            DMRGConfig(ncas=4, nelecas=(3, 2), spin_soe="resolved", symm_type="SU2")

    def test_invalid_spin_soe_raises(self) -> None:
        with pytest.raises(ValueError, match="spin_soe"):
            DMRGConfig(ncas=4, nelecas=4, spin_soe="bogus")  # type: ignore[arg-type]

    def test_reorder_fiedler_valid(self) -> None:
        cfg = DMRGConfig(ncas=4, nelecas=4, reorder="fiedler")
        assert cfg.reorder == "fiedler"

    def test_invalid_reorder_raises(self) -> None:
        with pytest.raises(ValueError, match="reorder"):
            DMRGConfig(ncas=4, nelecas=4, reorder="bogus")  # type: ignore[arg-type]

    def test_unrestricted_override_valid(self) -> None:
        cfg = DMRGConfig(ncas=4, nelecas=(3, 1), unrestricted=True)
        assert cfg.unrestricted is True

    def test_unrestricted_with_su2_raises(self) -> None:
        with pytest.raises(ValueError, match="symm_type='SZ'"):
            DMRGConfig(ncas=4, nelecas=4, unrestricted=True, symm_type="SU2")

    def test_backend_defaults_to_block2_on_the_cpu(self) -> None:
        cfg = DMRGConfig(ncas=6, nelecas=6)
        assert (cfg.backend, cfg.device) == ("block2", "cpu")

    def test_exa_backend_on_a_gpu(self) -> None:
        cfg = DMRGConfig(ncas=6, nelecas=6, backend="exa", device="gpu")
        assert cfg.device == "gpu"

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"backend": "exa-dmrg"}, "Invalid backend"),
            ({"backend": "exa", "device": "cuda"}, "Invalid device"),
            ({"device": "gpu"}, "requires `backend='exa'`"),
            ({"conv_tol": 0.0}, "`conv_tol` must be positive"),
            ({"conv_tol": float("nan")}, "`conv_tol` must be positive"),
        ],
    )
    def test_invalid_backend_options_raise(self, options, message) -> None:
        with pytest.raises(ValueError, match=message):
            DMRGConfig(ncas=6, nelecas=6, **options)

    def test_zero_ncas_raises(self) -> None:
        with pytest.raises(ValueError, match="ncas"):
            DMRGConfig(ncas=0, nelecas=4)

    def test_negative_ncas_raises(self) -> None:
        with pytest.raises(ValueError, match="ncas"):
            DMRGConfig(ncas=-1, nelecas=4)

    def test_zero_nelecas_raises(self) -> None:
        with pytest.raises(ValueError, match="nelecas"):
            DMRGConfig(ncas=4, nelecas=0)

    def test_negative_nelecas_raises(self) -> None:
        with pytest.raises(ValueError, match="nelecas"):
            DMRGConfig(ncas=4, nelecas=-2)

    def test_nelecas_tuple_valid(self) -> None:
        cfg = DMRGConfig(ncas=10, nelecas=(6, 4))
        assert cfg.nelecas == (6, 4)

    def test_nelecas_tuple_closed_shell_valid(self) -> None:
        cfg = DMRGConfig(ncas=10, nelecas=(5, 5))
        assert cfg.nelecas == (5, 5)

    def test_nelecas_tuple_nalpha_lt_nbeta_raises(self) -> None:
        with pytest.raises(ValueError, match="nelecas"):
            DMRGConfig(ncas=10, nelecas=(2, 4))

    def test_nelecas_tuple_negative_nbeta_raises(self) -> None:
        with pytest.raises(ValueError, match="nelecas"):
            DMRGConfig(ncas=10, nelecas=(3, -1))

    def test_zero_max_bond_dim_raises(self) -> None:
        with pytest.raises(ValueError, match="max_bond_dim"):
            DMRGConfig(ncas=4, nelecas=4, max_bond_dim=0)

    def test_negative_max_bond_dim_raises(self) -> None:
        with pytest.raises(ValueError, match="max_bond_dim"):
            DMRGConfig(ncas=4, nelecas=4, max_bond_dim=-4)

    def test_non_multiple_of_4_max_bond_dim_raises(self) -> None:
        with pytest.raises(ValueError, match="max_bond_dim"):
            DMRGConfig(ncas=4, nelecas=4, max_bond_dim=250)

    def test_valid_max_bond_dim(self) -> None:
        cfg = DMRGConfig(ncas=4, nelecas=4, max_bond_dim=500)
        assert cfg.max_bond_dim == 500

    def test_invalid_symm_type_raises(self) -> None:
        with pytest.raises(ValueError, match="symm_type"):
            DMRGConfig(ncas=4, nelecas=4, symm_type="SU3")  # type: ignore[arg-type]

    def test_su2_symm_type_valid(self) -> None:
        cfg = DMRGConfig(ncas=4, nelecas=4, symm_type="SU2")
        assert cfg.symm_type == "SU2"

    def test_negative_verbosity_raises(self) -> None:
        with pytest.raises(ValueError, match="verbosity"):
            DMRGConfig(ncas=4, nelecas=4, verbosity=-1)

    def test_zero_verbosity_valid(self) -> None:
        cfg = DMRGConfig(ncas=4, nelecas=4, verbosity=0)
        assert cfg.verbosity == 0


class TestEntropyConfig:
    def test_valid_default_config(self) -> None:
        cfg = EntropyConfig()
        assert cfg.fraction == 0.1
        assert cfg.fraction_type == "r"
        assert cfg.ranking == "global"

    def test_relative_fraction_above_one_raises(self) -> None:
        with pytest.raises(ValueError, match="fraction"):
            EntropyConfig(fraction=1.5, fraction_type="r")

    def test_relative_fraction_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="fraction"):
            EntropyConfig(fraction=-0.1, fraction_type="r")

    def test_absolute_fraction_above_one_valid(self) -> None:
        cfg = EntropyConfig(fraction=1.5, fraction_type="a")
        assert cfg.fraction == 1.5

    def test_absolute_fraction_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="fraction"):
            EntropyConfig(fraction=-0.1, fraction_type="a")

    def test_invalid_fraction_type_raises(self) -> None:
        with pytest.raises(ValueError, match="fraction_type"):
            EntropyConfig(fraction_type="x")  # type: ignore[arg-type]

    def test_invalid_empty_fraction_raises(self) -> None:
        with pytest.raises(ValueError, match="fraction"):
            EntropyConfig(fraction="")  # type: ignore[arg-type]

    def test_invalid_fraction_type_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="fraction_type"):
            EntropyConfig(fraction_type="")  # type: ignore[arg-type]

    def test_invalid_ranking_raises(self) -> None:
        with pytest.raises(ValueError, match="ranking"):
            EntropyConfig(ranking="invalid")  # type: ignore[arg-type]

    def test_invalid_empty_ranking_raises(self) -> None:
        with pytest.raises(ValueError, match="ranking"):
            EntropyConfig(ranking="")  # type: ignore[arg-type]

    def test_subset_ranking_valid(self) -> None:
        cfg = EntropyConfig(ranking="subset")
        assert cfg.ranking == "subset"


class TestProjectionConfig:
    def test_valid_config_defaults(self) -> None:
        cfg = ProjectionConfig(ao_labels=["C 2pz"])
        assert cfg.ao_labels == ["C 2pz"]
        assert cfg.basis == "minao"
        assert cfg.contribution == 0.5
        assert cfg.contribution_type == "a"
        assert cfg.top_n is None
        assert cfg.ranking == "subset"

    def test_valid_config_all_fields(self) -> None:
        cfg = ProjectionConfig(
            ao_labels=["C 2pz", "Fe 3d"],
            basis="ccpvdz",
            contribution=[0.3, 0.5],
            contribution_type="r",
            top_n=5,
            ranking="global",
        )
        assert cfg.ao_labels == ["C 2pz", "Fe 3d"]
        assert cfg.basis == "ccpvdz"
        assert cfg.contribution == [0.3, 0.5]
        assert cfg.contribution_type == "r"
        assert cfg.top_n == 5
        assert cfg.ranking == "global"

    def test_ao_labels_non_string_raises(self) -> None:
        with pytest.raises(ValueError, match="ao_labels"):
            ProjectionConfig(ao_labels=["C 2pz", 123])  # type: ignore[list-item]

    def test_ao_labels_empty_string_raises(self) -> None:
        with pytest.raises(ValueError, match="ao_labels"):
            ProjectionConfig(ao_labels=["C 2pz", ""])  # type: ignore[list-item]

    def test_ao_labels_non_string_inner_list_raises(self) -> None:
        with pytest.raises(ValueError, match="ao_labels"):
            ProjectionConfig(ao_labels=[["C 2pz", 123]])  # type: ignore[list-item]

    def test_ao_labels_empty_inner_list_raises(self) -> None:
        with pytest.raises(ValueError, match="ao_labels"):
            ProjectionConfig(ao_labels=[[]])  # type: ignore[list-item]

    def test_ao_labels_non_string_grouped_entry_raises(self) -> None:
        with pytest.raises(ValueError, match="ao_labels"):
            ProjectionConfig(ao_labels=["C 2pz", ["C 2px", 123]])  # type: ignore[list-item]

    def test_ao_labels_empty_grouped_entry_raises(self) -> None:
        with pytest.raises(ValueError, match="ao_labels"):
            ProjectionConfig(ao_labels=["C 2pz", []])  # type: ignore[list-item]

    def test_ao_labels_empty_inner_grouped_entry_raises(self) -> None:
        with pytest.raises(ValueError, match="ao_labels"):
            ProjectionConfig(ao_labels=["C 2pz", ["C 2px", []]])  # type: ignore[list-item]

    def test_ao_labels_non_list_raises(self) -> None:
        with pytest.raises(ValueError, match="ao_labels"):
            ProjectionConfig(ao_labels="C 2pz")  # type: ignore[arg-type]

    def test_empty_ao_labels_raises(self) -> None:
        with pytest.raises(ValueError, match="ao_labels"):
            ProjectionConfig(ao_labels=[])

    def test_invalid_contribution_type_raises(self) -> None:
        with pytest.raises(ValueError, match="contribution_type"):
            ProjectionConfig(ao_labels=["C 2pz"], contribution_type="x")  # type: ignore[arg-type]

    def test_invalid_ranking_raises(self) -> None:
        with pytest.raises(ValueError, match="ranking"):
            ProjectionConfig(ao_labels=["C 2pz"], ranking="bad")  # type: ignore[arg-type]

    def test_relative_contribution_above_one_raises(self) -> None:
        with pytest.raises(ValueError, match="contribution"):
            ProjectionConfig(
                ao_labels=["C 2pz"], contribution=1.5, contribution_type="r"
            )

    def test_relative_contribution_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="contribution"):
            ProjectionConfig(
                ao_labels=["C 2pz"], contribution=-0.1, contribution_type="r"
            )

    def test_absolute_contribution_above_one_valid(self) -> None:
        cfg = ProjectionConfig(
            ao_labels=["C 2pz"], contribution=1.5, contribution_type="a"
        )
        assert cfg.contribution == 1.5

    def test_absolute_contribution_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="contribution"):
            ProjectionConfig(
                ao_labels=["C 2pz"], contribution=-0.1, contribution_type="a"
            )

    def test_contribution_list_valid(self) -> None:
        cfg = ProjectionConfig(ao_labels=["C 2pz", "Fe 3d"], contribution=[0.3, 0.5])
        assert cfg.contribution == [0.3, 0.5]

    def test_contribution_empty_list_raises(self) -> None:
        with pytest.raises(ValueError, match="contribution"):
            ProjectionConfig(ao_labels=["C 2pz"], contribution=[])  # type: ignore[arg-type]

    def test_contribution_list_relative_above_one_raises(self) -> None:
        with pytest.raises(ValueError, match="contribution"):
            ProjectionConfig(
                ao_labels=["C 2pz", "Fe 3d"],
                contribution=[0.5, 1.5],
                contribution_type="r",
            )

    def test_contribution_list_absolute_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="contribution"):
            ProjectionConfig(
                ao_labels=["C 2pz", "Fe 3d"],
                contribution=[0.5, -0.1],
                contribution_type="a",
            )

    def test_zero_top_n_raises(self) -> None:
        with pytest.raises(ValueError, match="top_n"):
            ProjectionConfig(ao_labels=["C 2pz"], top_n=0)

    def test_negative_top_n_raises(self) -> None:
        with pytest.raises(ValueError, match="top_n"):
            ProjectionConfig(ao_labels=["C 2pz"], top_n=-1)

    def test_positive_top_n_valid(self) -> None:
        cfg = ProjectionConfig(ao_labels=["C 2pz"], top_n=5)
        assert cfg.top_n == 5

    def test_multiple_ao_labels_valid(self) -> None:
        cfg = ProjectionConfig(ao_labels=["C 2pz", "C 2px", "C 2py"])
        assert len(cfg.ao_labels) == 3

    def test_grouped_ao_label_entry_valid(self) -> None:
        cfg = ProjectionConfig(ao_labels=["C 2pz", ["C 2px", "C 2py"]])
        assert len(cfg.ao_labels) == 2

    def test_all_grouped_ao_labels_valid(self) -> None:
        cfg = ProjectionConfig(ao_labels=[["C 2pz", "C 2px"], ["Fe 3d", "Fe 4d"]])
        assert len(cfg.ao_labels) == 2


class TestOutputConfig:
    def test_valid_default_config(self) -> None:
        cfg = OutputConfig()
        assert cfg.saving_folder == "./aegiss_output/"
        assert cfg.saving_prefix == "aegiss_selection"
        assert cfg.save_orb is True
        assert cfg.save_plots is False
        assert cfg.save_entropies is False

    def test_empty_saving_folder_raises(self) -> None:
        with pytest.raises(ValueError, match="saving_folder"):
            OutputConfig(saving_folder="")

    def test_empty_saving_prefix_raises(self) -> None:
        with pytest.raises(ValueError, match="saving_prefix"):
            OutputConfig(saving_prefix="")
