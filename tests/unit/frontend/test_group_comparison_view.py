from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import pytest

from guppy.analysis.standard_io import write_psth_significance_to_hdf5
from guppy.frontend.group_comparison_view import (
    GroupComparisonView,
    build_group_comparison_view,
    comparison_psths,
    describe_group_comparison,
)
from guppy.utils.group_comparisons import write_comparison_manifest


def write_result(comparison_folder: Path, name: str, *, tested: bool) -> None:
    timestamps = np.linspace(-1.0, 1.0, 5)
    table = pd.DataFrame(
        {
            "timestamps": timestamps,
            "mean_a": np.full(5, 2.0),
            "err_a": np.full(5, 0.1),
            "mean_b": np.full(5, 1.0),
            "err_b": np.full(5, 0.1),
            "estimate": np.full(5, 1.0),
            "ci_lower": np.full(5, 0.5) if tested else np.full(5, np.nan),
            "ci_upper": np.full(5, 1.5) if tested else np.full(5, np.nan),
            "significant": np.ones(5, dtype=int) if tested else np.zeros(5, dtype=int),
            "alpha": 0.05,
            "n": 4,
            "n_b": 4,
            "paired": 1,
        }
    )
    write_psth_significance_to_hdf5(filepath=comparison_folder, significance=table, name=name)


@pytest.fixture
def comparison_folder(tmp_path):
    folder = tmp_path / "drug_vs_saline_comparison"
    folder.mkdir()
    write_comparison_manifest(
        comparison_folder=str(folder),
        group_folder_a=str(tmp_path / "drug_group"),
        group_folder_b=str(tmp_path / "saline_group"),
    )
    write_result(folder, "reward_dms_z_score_dms", tested=True)
    write_result(folder, "lever_dms_z_score_dms", tested=False)
    return str(folder)


class TestComparisonPsths:
    def test_lists_the_results_sorted(self, comparison_folder):
        assert comparison_psths(comparison_folder) == ["lever_dms_z_score_dms", "reward_dms_z_score_dms"]


class TestDescribeGroupComparison:
    def test_paired(self):
        caption = describe_group_comparison(name_a="drug", name_b="saline", paired=True, n=4, n_b=4, tested=True)

        assert caption == (
            "**drug** minus **saline**. Paired: the groups share their units, so the 4 units in both are compared "
            "within each unit."
        )

    def test_unpaired_and_untested(self):
        caption = describe_group_comparison(name_a="male", name_b="female", paired=False, n=5, n_b=6, tested=False)

        assert caption == (
            "**male** and **female**. Unpaired: the groups share no units, so 5 and 6 units are compared as "
            "independent samples. No significance test was computed for this comparison."
        )


class TestGroupComparisonView:
    def test_names_the_groups_from_the_manifest(self, comparison_folder, panel_extension):
        view = GroupComparisonView(comparison_folder)

        assert (view.name_a, view.name_b) == ("drug", "saline")

    def test_hides_the_difference_plot_for_an_untested_result(self, comparison_folder, panel_extension):
        view = GroupComparisonView(comparison_folder)

        assert view.psth_select.value == "lever_dms_z_score_dms"
        assert view.difference_pane.visible is False

    def test_shows_the_difference_plot_once_a_tested_result_is_selected(self, comparison_folder, panel_extension):
        view = GroupComparisonView(comparison_folder)

        view.psth_select.value = "reward_dms_z_score_dms"

        assert view.difference_pane.visible is True
        assert view.caption.object.startswith("**drug** minus **saline**.")


class TestBuildGroupComparisonView:
    def test_notes_an_empty_comparison(self, tmp_path, panel_extension):
        folder = tmp_path / "a_vs_b_comparison"
        folder.mkdir()

        view = build_group_comparison_view(str(folder))

        assert isinstance(view, pn.Column)
        assert view[0].object == "_These two groups share no PSTH to compare._"
