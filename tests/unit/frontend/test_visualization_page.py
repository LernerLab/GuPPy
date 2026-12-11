import numpy as np
import pandas as pd
import panel as pn
import pytest

from guppy.analysis.standard_io import write_psth_significance_to_hdf5
from guppy.frontend.across_runs_view import OutputFolder
from guppy.frontend.visualization_page import VisualizationPage
from guppy.utils.group_comparisons import write_comparison_manifest

DASHBOARD_TABS = ["PSTH", "Heat Map", "Tonic", "Binned", "Covariates", "Significance"]


def field_labels(layout):
    """Return the text of the toolbar field labels shown inside a layout, in order."""
    labels = [pane.object for pane in layout.select(pn.pane.HTML) if "white-space: nowrap" in pane.object]
    return [label.split(">")[1].split("<")[0] for label in labels]


def folder_selects(layout, output_folders):
    """Return the Output Folder dropdowns inside a layout: the selects offering the page's folders."""
    paths = {output_folder.path for output_folder in output_folders}
    return [widget for widget in layout.select(pn.widgets.Select) if set(widget.values) == paths]


def tab(page, name):
    """Return one of the page's tabs by name."""
    return page.dashboard.tabs[page.dashboard.tab_names.index(name)]


@pytest.fixture
def output_folders(make_psth_output_folder):
    """Two runs with both events; the second also has ΔF/F results."""
    mouse_01 = make_psth_output_folder("mouse_01/output_1", events=["reward", "cue"], mean=[0.0, 1.0, 2.0])
    mouse_02 = make_psth_output_folder(
        "mouse_02/output_1", events=["reward", "cue"], mean=[3.0, 4.0, 5.0], metrics=("z_score", "dff")
    )
    return [
        OutputFolder(path=str(mouse_01), label="mouse_01", events=["reward", "cue"], available_metrics=["z_score"]),
        OutputFolder(
            path=str(mouse_02), label="mouse_02", events=["reward", "cue"], available_metrics=["z_score", "dff"]
        ),
    ]


@pytest.fixture
def page(output_folders, panel_extension):
    return VisualizationPage(output_folders=output_folders, x_min=-1.0, x_max=1.0)


@pytest.fixture
def single_folder_page(output_folders, panel_extension):
    return VisualizationPage(output_folders=output_folders[:1], x_min=-1.0, x_max=1.0)


@pytest.fixture
def comparison_folder(tmp_path):
    """A drug vs. saline comparison holding one result."""
    folder = tmp_path / "groups" / "treatment" / "drug_vs_saline_comparison"
    folder.mkdir(parents=True)
    write_comparison_manifest(
        comparison_folder=str(folder),
        group_folder_a=str(folder.parent / "drug_group"),
        group_folder_b=str(folder.parent / "saline_group"),
    )
    timestamps = np.array([-1.0, 0.0, 1.0])
    significance = pd.DataFrame(
        {
            "timestamps": timestamps,
            "mean_a": [0.0, 2.0, 1.0],
            "err_a": [0.1, 0.1, 0.1],
            "mean_b": [0.0, 1.0, 1.0],
            "err_b": [0.1, 0.1, 0.1],
            "estimate": [0.0, 1.0, 0.0],
            "ci_lower": [-0.5, 0.5, -0.5],
            "ci_upper": [0.5, 1.5, 0.5],
            "significant": [0, 1, 0],
            "alpha": 0.05,
            "n": 4,
            "n_b": 4,
            "paired": 1,
        }
    )
    write_psth_significance_to_hdf5(filepath=folder, significance=significance, name="reward_dms_z_score_dms")
    return str(folder)


class TestVisualizationPage:
    def test_opens_on_the_first_folders_dashboard(self, page, output_folders):
        assert page.dashboard.filepath == output_folders[0].path
        assert page.dashboard.plotter.event_selector_objects == ["reward_dms", "cue_dms"]

    def test_is_named_for_how_many_folders_it_offers(self, page):
        assert page.name == "2 Output Folders"

    def test_a_single_folder_page_is_named_for_the_folder(self, single_folder_page):
        assert single_folder_page.name == "mouse_01"

    @pytest.mark.parametrize("name", DASHBOARD_TABS)
    def test_each_dashboard_tab_leads_its_toolbar_with_the_output_folder(self, page, name):
        assert field_labels(tab(page, name))[0] == "Output Folder"

    @pytest.mark.parametrize("name", DASHBOARD_TABS)
    def test_each_dropdown_offers_every_folder_and_shows_the_current_one(self, page, output_folders, name):
        (select,) = folder_selects(tab(page, name), output_folders)

        assert select.options == {"mouse_01": output_folders[0].path, "mouse_02": output_folders[1].path}
        assert select.value == output_folders[0].path

    def test_the_across_runs_tab_has_no_output_folder_dropdown(self, page, output_folders):
        assert folder_selects(tab(page, "Across Runs"), output_folders) == []

    def test_one_folder_has_no_output_folder_dropdown(self, single_folder_page, output_folders):
        assert folder_selects(single_folder_page.layout, output_folders[:1]) == []
        assert "Output Folder" not in field_labels(single_folder_page.layout)

    def test_choosing_a_folder_in_any_tabs_dropdown_shows_its_dashboard(self, page, output_folders):
        (select,) = folder_selects(tab(page, "Binned"), output_folders)

        select.value = output_folders[1].path

        assert page.dashboard.filepath == output_folders[1].path
        (new_select,) = folder_selects(tab(page, "PSTH"), output_folders)
        assert new_select.value == output_folders[1].path

    def test_the_across_runs_tab_follows_the_dashboards_own(self, page):
        assert page.dashboard.tab_names == [
            "PSTH",
            "Heat Map",
            "Tonic",
            "Binned",
            "Covariates",
            "Significance",
            "Across Runs",
        ]

    def test_group_comparisons_follow_the_across_runs_tab(self, output_folders, comparison_folder, panel_extension):
        page = VisualizationPage(
            output_folders=output_folders, x_min=-1.0, x_max=1.0, comparison_folders=[comparison_folder]
        )

        assert page.dashboard.tab_names[-2:] == ["Across Runs", "Group Comparisons"]

    def test_no_comparisons_have_no_group_comparisons_tab(self, page):
        assert "Group Comparisons" not in page.dashboard.tab_names

    def test_one_folder_has_no_across_runs_tab(self, single_folder_page):
        assert "Across Runs" not in single_folder_page.dashboard.tab_names

    def test_choosing_a_folder_shows_its_dashboard(self, page, output_folders):
        page.choose_folder(path=output_folders[1].path)

        assert page.dashboard.filepath == output_folders[1].path
        assert page.layout[0] is page.dashboard.tabs

    def test_choosing_a_folder_keeps_the_open_tab(self, page, output_folders):
        page.dashboard.tabs.active = 1

        page.choose_folder(path=output_folders[1].path)

        assert page.dashboard.tab_names[page.dashboard.tabs.active] == "Heat Map"

    def test_choosing_a_folder_keeps_the_chosen_event(self, page, output_folders):
        page.dashboard.plotter.event_selector = "cue_dms"
        page.dashboard.plotter.event_selector_heatmap = "cue_dms"

        page.choose_folder(path=output_folders[1].path)

        assert page.dashboard.plotter.event_selector == "cue_dms"
        assert page.dashboard.plotter.event_selector_heatmap == "cue_dms"

    def test_choosing_a_folder_without_the_chosen_metric_falls_back_to_its_first(self, page, output_folders):
        page.choose_folder(path=output_folders[1].path)
        metric_select = next(
            widget for widget in page.dashboard._psth_tab.select(pn.widgets.Select) if "dff" in widget.values
        )
        metric_select.value = "dff"
        assert page.dashboard.metric == "dff"

        page.choose_folder(path=output_folders[0].path)

        assert page.dashboard.metric == "z_score"
