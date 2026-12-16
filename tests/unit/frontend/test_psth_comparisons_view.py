import json
import re

import holoviews as hv
import numpy as np
import pandas as pd
import pytest

from guppy.analysis.io_utils import PSTH_SIGNIFICANCE_DIRNAME
from guppy.analysis.standard_io import write_psth_significance_to_hdf5
from guppy.frontend.psth_comparisons_view import (
    PsthComparisonsView,
    comparison_facts,
    folder_comparisons,
    folder_unit,
    group_comparison_results,
)
from guppy.frontend.visualization_page import OutputFolder
from guppy.utils.group_comparisons import write_comparison_manifest

TIMESTAMPS = [-1.0, 0.0, 1.0]


def facts(html: str) -> dict[str, str]:
    """Read the labeled values out of a facts row."""
    return dict(re.findall(r"<div style='[^']*'>([^<]+)</div><div style='[^']*'>([^<]+)</div>", html))


def significance(*, n: int, n_b: int | None = None, paired: int | None = None, **columns) -> pd.DataFrame:
    """A significance table over ``TIMESTAMPS``, significant at the last timepoint."""
    table = pd.DataFrame(
        {
            "timestamps": TIMESTAMPS,
            **columns,
            "estimate": [0.0, 0.5, 1.0],
            "ci_lower": [-1.0, -0.5, 0.5],
            "ci_upper": [1.0, 1.5, 1.5],
            "significant": [0, 0, 1],
            "alpha": 0.05,
            "n": n,
        }
    )
    if n_b is not None:
        table["n_b"] = n_b
        table["paired"] = paired
    return table


def unit_traces(overlay: hv.Overlay) -> dict[str, list[list[float]]]:
    """Read each group's unit traces out of a unit-traces plot, keyed by the group's name."""
    return {
        layer.label: [path[:, 1].tolist() for path in layer.split(datatype="array")]
        for layer in overlay
        if isinstance(layer, hv.Path)
    }


def write_significance(folder, name: str, table: pd.DataFrame) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_psth_significance_to_hdf5(filepath=folder, significance=table, name=name)


@pytest.fixture
def run_folder(make_psth_output_folder):
    """A session run whose reward response was tested against baseline and against its cue response."""
    folder = make_psth_output_folder("mouse_01/output_1", events=["reward", "cue"], mean=[0.0, 1.0, 2.0])
    results = folder / PSTH_SIGNIFICANCE_DIRNAME
    write_significance(results, "reward_dms_z_score_dms", significance(n=40))
    write_significance(results, "reward_vs_cue_dms_z_score_dms", significance(n=40, n_b=35, paired=0))
    return folder


@pytest.fixture
def group_folders(make_psth_output_folder):
    """Drug and saline groups of subjects, each tested against baseline, and their comparison."""
    folders = {}
    for name in ("drug", "saline"):
        mean = [1.0, 2.0, 3.0] if name == "drug" else [0.0, 1.0, 2.0]
        folder = make_psth_output_folder(f"groups/treatment/{name}_group", events=["reward"], mean=mean)
        (folder / "group_members.json").write_text(
            json.dumps({"member_run_folders": [], "unit_of_analysis": "subject", "member_units": {}})
        )
        write_significance(folder / PSTH_SIGNIFICANCE_DIRNAME, "reward_dms_z_score_dms", significance(n=5))
        folders[name] = folder
    comparison = folders["drug"].parent / "drug_vs_saline_comparison"
    comparison.mkdir()
    write_comparison_manifest(
        comparison_folder=str(comparison), group_folder_a=str(folders["drug"]), group_folder_b=str(folders["saline"])
    )
    write_significance(
        comparison,
        "reward_dms_z_score_dms",
        significance(n=5, n_b=5, paired=1, mean_a=[1.0, 2.0, 3.0], err_a=0.1, mean_b=[0.0, 1.0, 2.0], err_b=0.1),
    )
    folders["comparison"] = comparison
    return folders


@pytest.fixture
def output_folders(run_folder, group_folders):
    return [
        OutputFolder(path=str(run_folder), label="mouse_01", events=["reward", "cue"], available_metrics=["z_score"]),
        OutputFolder(
            path=str(group_folders["drug"]), label="drug_group", events=["reward"], available_metrics=["z_score"]
        ),
    ]


@pytest.fixture
def view(output_folders, group_folders, panel_extension):
    return PsthComparisonsView(output_folders=output_folders, comparison_folders=[str(group_folders["comparison"])])


class TestFolderUnit:
    def test_a_run_folders_unit_is_the_trial(self, run_folder):
        assert folder_unit(str(run_folder)) == "Trial"

    def test_a_groups_unit_is_its_unit_of_analysis_column(self, group_folders):
        assert folder_unit(str(group_folders["drug"])) == "subject"

    def test_a_group_with_the_session_unit_has_it(self, group_folders):
        (group_folders["drug"] / "group_members.json").write_text(
            json.dumps({"member_run_folders": [], "unit_of_analysis": "Session"})
        )

        assert folder_unit(str(group_folders["drug"])) == "Session"

    def test_a_group_written_before_units_of_analysis_has_the_session_unit(self, group_folders):
        # Group Analysis kept one column per member session before it recorded a unit of analysis.
        (group_folders["drug"] / "group_members.json").write_text(json.dumps({"member_run_folders": []}))

        assert folder_unit(str(group_folders["drug"])) == "Session"


class TestFolderComparisons:
    def test_finds_each_result_by_metric_and_events(self, run_folder):
        found = folder_comparisons(path=str(run_folder), events=["reward", "cue"], metrics=["z_score"])

        assert found == {
            ("z_score", "reward_dms", None): "reward_dms_z_score_dms",
            ("z_score", "reward_dms", "cue_dms"): "reward_vs_cue_dms_z_score_dms",
        }

    def test_a_folder_without_results_has_none(self, make_psth_output_folder):
        folder = make_psth_output_folder("mouse_02/output_1", events=["reward"], mean=[0.0, 1.0, 2.0])

        assert folder_comparisons(path=str(folder), events=["reward"], metrics=["z_score"]) == {}


class TestGroupComparisonResults:
    def test_finds_each_result_by_metric_and_event(self, group_folders):
        assert group_comparison_results(str(group_folders["comparison"])) == {
            ("z_score", "reward_dms"): "reward_dms_z_score_dms"
        }

    def test_finds_a_result_at_a_recording_site_holding_an_underscore(self, make_psth_output_folder):
        groups = [
            make_psth_output_folder(
                f"groups/treatment/{name}_group", events=["reward"], mean=[0.0, 1.0, 2.0], recording_site="left_dms"
            )
            for name in ("drug", "saline")
        ]
        comparison = groups[0].parent / "drug_vs_saline_comparison"
        comparison.mkdir()
        write_comparison_manifest(
            comparison_folder=str(comparison), group_folder_a=str(groups[0]), group_folder_b=str(groups[1])
        )
        write_significance(comparison, "reward_left_dms_z_score_left_dms", significance(n=5, n_b=5, paired=1))

        assert group_comparison_results(str(comparison)) == {
            ("z_score", "reward_left_dms"): "reward_left_dms_z_score_left_dms"
        }


class TestComparisonFacts:
    def test_a_single_side_has_no_design(self):
        assert facts(comparison_facts(comparison="reward_dms vs zero", n="40", design=None)) == {
            "Comparison": "reward_dms vs zero",
            "n": "40",
        }


class TestPsthComparisonsView:
    def test_nothing_computed_leaves_it_empty(self, make_psth_output_folder, panel_extension):
        folder = make_psth_output_folder("mouse_02/output_1", events=["reward"], mean=[0.0, 1.0, 2.0])
        output_folder = OutputFolder(
            path=str(folder), label="mouse_02", events=["reward"], available_metrics=["z_score"]
        )

        assert PsthComparisonsView(output_folders=[output_folder], comparison_folders=[]).is_empty

    def test_the_baseline_card_offers_every_folder_with_a_test(self, view, output_folders):
        assert view.baseline_card.folder_select.options == {
            "mouse_01": output_folders[0].path,
            "drug_group": output_folders[1].path,
        }

    def test_a_run_folders_baseline_test_is_locked_to_the_trial(self, view):
        card = view.baseline_card

        assert card.unit_select.value == "Trial"
        assert card.unit_select.disabled
        assert facts(card.caption.object) == {"Comparison": "reward_dms vs zero", "n": "40"}

    def test_a_run_folders_baseline_test_draws_each_trial(self, view):
        card = view.baseline_card

        assert card.traces_pane.visible
        assert unit_traces(card.traces_pane.object) == {"reward_dms": [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]]}
        assert card.traces_pane.object.opts.get().kwargs["title"] == "One Trace per Trial"

    def test_the_traces_mark_where_the_test_is_significant(self, view):
        bar = list(view.baseline_card.traces_pane.object)[-1]

        assert isinstance(bar, hv.Rectangles)
        assert bar.array()[:, [0, 2]].tolist() == [[1.0, 1.0]]

    def test_no_plot_shares_its_axes_with_another(self, view):
        for card in (view.baseline_card, view.events_card, view.groups_card):
            for pane in (card.upper_pane, card.traces_pane, card.lower_pane):
                assert pane.linked_axes is False

    def test_a_groups_baseline_test_is_locked_to_its_unit(self, view, output_folders):
        card = view.baseline_card

        card.folder_select.value = output_folders[1].path

        assert card.unit_select.value == "subject"
        assert facts(card.caption.object)["n"] == "5"

    def test_the_events_card_offers_only_folders_with_a_pair(self, view):
        card = view.events_card

        assert list(card.folder_select.options) == ["mouse_01"]
        assert (card.event_a_select.value, card.event_b_select.value) == ("reward_dms", "cue_dms")
        assert facts(card.caption.object) == {
            "Comparison": "reward_dms − cue_dms",
            "n": "40 and 35",
            "Design": "Unpaired",
        }

    def test_the_events_card_draws_each_trial_of_both_events(self, view):
        assert unit_traces(view.events_card.traces_pane.object) == {
            "reward_dms": [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
            "cue_dms": [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
        }

    def test_the_events_card_draws_a_recording_site_holding_an_underscore(
        self, make_psth_output_folder, panel_extension
    ):
        folder = make_psth_output_folder(
            "mouse_03/output_1", events=["reward", "cue"], mean=[0.0, 1.0, 2.0], recording_site="left_dms"
        )
        write_significance(
            folder / PSTH_SIGNIFICANCE_DIRNAME,
            "reward_vs_cue_left_dms_z_score_left_dms",
            significance(n=2, n_b=2, paired=0),
        )
        output_folder = OutputFolder(
            path=str(folder), label="mouse_03", events=["reward", "cue"], available_metrics=["z_score"]
        )

        card = PsthComparisonsView(output_folders=[output_folder], comparison_folders=[]).events_card

        assert unit_traces(card.traces_pane.object) == {
            "reward_left_dms": [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
            "cue_left_dms": [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
        }

    def test_an_event_pair_written_without_its_design_reads_as_unpaired(
        self, run_folder, output_folders, panel_extension
    ):
        # Step 4 recorded no design before it learned to pair, when every pair was computed unpaired.
        write_significance(
            run_folder / PSTH_SIGNIFICANCE_DIRNAME,
            "reward_vs_cue_dms_z_score_dms",
            significance(n=40, n_b=35, paired=0).drop(columns="paired"),
        )

        card = PsthComparisonsView(output_folders=output_folders, comparison_folders=[]).events_card

        assert facts(card.caption.object)["Design"] == "Unpaired"

    def test_the_groups_card_reads_the_comparison_group_analysis_wrote(self, view):
        card = view.groups_card

        assert (card.column_select.value, card.group_a_select.value, card.group_b_select.value) == (
            "treatment",
            "drug",
            "saline",
        )
        assert card.unit_select.value == "subject"
        assert facts(card.caption.object) == {"Comparison": "drug − saline", "n": "5 in both", "Design": "Paired"}
        assert card.lower_pane.visible

    def test_the_groups_card_draws_each_unit_of_both_groups(self, view):
        card = view.groups_card

        assert card.traces_pane.visible
        assert unit_traces(card.traces_pane.object) == {
            "drug": [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
            "saline": [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]],
        }
        assert card.traces_pane.object.opts.get().kwargs["title"] == "One Trace per Subject"

    def test_an_untested_group_comparison_shows_no_difference_plot(
        self, group_folders, output_folders, panel_extension
    ):
        untested = significance(n=2, n_b=2, paired=0, mean_a=0.0, err_a=0.1, mean_b=0.0, err_b=0.1)
        untested[["ci_lower", "ci_upper"]] = np.nan
        untested["significant"] = 0
        write_significance(group_folders["comparison"], "reward_dms_z_score_dms", untested)

        card = PsthComparisonsView(
            output_folders=output_folders, comparison_folders=[str(group_folders["comparison"])]
        ).groups_card

        assert facts(card.caption.object)["Design"] == "Unpaired, not tested"
        assert not card.lower_pane.visible
