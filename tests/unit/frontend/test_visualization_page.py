import panel as pn
import pytest

from guppy.frontend.across_runs_view import OutputFolder
from guppy.frontend.visualization_page import VisualizationPage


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


class TestVisualizationPage:
    def test_opens_on_the_first_folders_dashboard(self, page, output_folders):
        assert page.dashboard.filepath == output_folders[0].path
        assert page.dashboard.plotter.event_selector_objects == ["reward_dms", "cue_dms"]

    def test_is_named_for_how_many_folders_it_offers(self, page):
        assert page.name == "2 Output Folders"

    def test_a_single_folder_page_is_named_for_the_folder(self, single_folder_page):
        assert single_folder_page.name == "mouse_01"

    def test_the_dropdown_offers_every_folder(self, page, output_folders):
        assert page.folder_select.options == {"mouse_01": output_folders[0].path, "mouse_02": output_folders[1].path}

    def test_the_dropdown_is_hidden_with_one_folder(self, single_folder_page):
        assert single_folder_page.layout[0].visible is False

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

    def test_one_folder_has_no_across_runs_tab(self, single_folder_page):
        assert "Across Runs" not in single_folder_page.dashboard.tab_names

    def test_choosing_a_folder_shows_its_dashboard(self, page, output_folders):
        page.folder_select.value = output_folders[1].path

        assert page.dashboard.filepath == output_folders[1].path
        assert page.layout[1] is page.dashboard.tabs

    def test_choosing_a_folder_keeps_the_open_tab(self, page, output_folders):
        page.dashboard.tabs.active = 1

        page.folder_select.value = output_folders[1].path

        assert page.dashboard.tab_names[page.dashboard.tabs.active] == "Heat Map"

    def test_choosing_a_folder_keeps_the_chosen_event(self, page, output_folders):
        page.dashboard.plotter.event_selector = "cue_dms"
        page.dashboard.plotter.event_selector_heatmap = "cue_dms"

        page.folder_select.value = output_folders[1].path

        assert page.dashboard.plotter.event_selector == "cue_dms"
        assert page.dashboard.plotter.event_selector_heatmap == "cue_dms"

    def test_choosing_a_folder_without_the_chosen_metric_falls_back_to_its_first(self, page, output_folders):
        page.folder_select.value = output_folders[1].path
        metric_select = next(
            widget for widget in page.dashboard._psth_tab.select(pn.widgets.Select) if "dff" in widget.values
        )
        metric_select.value = "dff"
        assert page.dashboard.metric == "dff"

        page.folder_select.value = output_folders[0].path

        assert page.dashboard.metric == "z_score"

    def test_the_dropdown_stands_aside_on_the_across_runs_tab(self, page):
        page.dashboard.tabs.active = page.dashboard.tab_names.index("Across Runs")

        assert page.layout[0].visible is False

        page.dashboard.tabs.active = 0
        assert page.layout[0].visible is True
