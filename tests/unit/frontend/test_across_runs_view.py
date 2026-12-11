import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest

from guppy.frontend.across_runs_view import (
    OVERLAY_HEIGHT,
    SIDE_BY_SIDE,
    AcrossRunsView,
    OutputFolder,
    build_across_runs_view,
    load_mean_trace,
    mean_psth_paths,
)


def field_labels(layout):
    """Return the text of the toolbar field labels shown inside a layout, in order."""
    labels = [pane.object for pane in layout.select(pn.pane.HTML) if "white-space: nowrap" in pane.object]
    return [label.split(">")[1].split("<")[0] for label in labels]


@pytest.fixture
def output_folders(make_psth_output_folder):
    """Three runs: mouse_01 and mouse_02 hold both events, mouse_03 only ``reward``; mouse_03 also has ΔF/F."""
    mouse_01 = make_psth_output_folder("mouse_01/output_1", events=["reward", "cue"], mean=[0.0, 1.0, 2.0])
    mouse_02 = make_psth_output_folder("mouse_02/output_1", events=["reward", "cue"], mean=[3.0, 4.0, 5.0])
    mouse_03 = make_psth_output_folder(
        "mouse_03/output_1", events=["reward"], mean=[6.0, 7.0, 8.0], metrics=("z_score", "dff")
    )
    return [
        OutputFolder(path=str(mouse_01), label="mouse_01", events=["reward", "cue"], available_metrics=["z_score"]),
        OutputFolder(path=str(mouse_02), label="mouse_02", events=["reward", "cue"], available_metrics=["z_score"]),
        OutputFolder(path=str(mouse_03), label="mouse_03", events=["reward"], available_metrics=["z_score", "dff"]),
    ]


@pytest.fixture
def view(output_folders, panel_extension):
    return AcrossRunsView(output_folders=output_folders)


class TestMeanPsthPaths:
    def test_maps_each_event_to_the_folders_holding_it(self, output_folders):
        paths = mean_psth_paths(output_folders=output_folders, metric="z_score")

        assert {event: list(by_folder) for event, by_folder in paths.items()} == {
            "reward_dms": ["mouse_01", "mouse_02", "mouse_03"],
            "cue_dms": ["mouse_01", "mouse_02"],
        }
        assert paths["cue_dms"]["mouse_02"].name == "cue_dms_z_score_dms.h5"

    def test_skips_folders_without_the_metric(self, output_folders):
        paths = mean_psth_paths(output_folders=output_folders, metric="dff")

        assert {event: list(by_folder) for event, by_folder in paths.items()} == {"reward_dms": ["mouse_03"]}


class TestLoadMeanTrace:
    def test_reads_time_mean_and_error(self, output_folders):
        trace = load_mean_trace(
            path=mean_psth_paths(output_folders=output_folders, metric="z_score")["cue_dms"]["mouse_02"]
        )

        pd.testing.assert_frame_equal(
            trace,
            pd.DataFrame({"timestamps": [-1.0, 0.0, 1.0], "mean": [3.0, 4.0, 5.0], "err": [0.5, 0.5, 0.5]}),
        )

    def test_thins_a_long_trace_to_at_most_two_thousand_points(self, tmp_path):
        path = tmp_path / "long.h5"
        pd.DataFrame({"timestamps": np.arange(5000.0), "mean": np.zeros(5000), "err": np.zeros(5000)}).to_hdf(
            path, key="df", mode="w"
        )

        trace = load_mean_trace(path=path)

        # Every third row of 5000 is kept: rows 0, 3, ..., 4998, which is 1667 rows.
        assert len(trace) == 1667
        np.testing.assert_array_equal(trace["timestamps"].to_numpy()[:3], [0.0, 3.0, 6.0])
        assert trace["timestamps"].iloc[-1] == 4998.0


class TestAcrossRunsView:
    def test_offers_the_metrics_any_folder_holds(self, view):
        assert view.param.metric.objects == ["z_score", "dff"]
        assert view.metric == "z_score"

    def test_opens_on_the_first_event_with_every_folder_holding_it(self, view):
        assert view.param.event.objects == ["reward_dms", "cue_dms"]
        assert view.event == "reward_dms"
        assert view.folders == ["mouse_01", "mouse_02", "mouse_03"]

    def test_a_new_event_keeps_the_chosen_folders_that_hold_it(self, view):
        view.folders = ["mouse_02", "mouse_03"]

        view.event = "cue_dms"

        assert view.param.folders.objects == ["mouse_01", "mouse_02"]
        assert view.folders == ["mouse_02"]

    def test_a_new_event_shows_every_folder_when_none_chosen_holds_it(self, view):
        view.folders = ["mouse_03"]

        view.event = "cue_dms"

        assert view.folders == ["mouse_01", "mouse_02"]

    def test_a_new_metric_offers_only_its_events_and_folders(self, view):
        view.metric = "dff"

        assert view.param.event.objects == ["reward_dms"]
        assert view.folders == ["mouse_03"]

    def test_colors_follow_the_palette_in_the_order_chosen(self, view):
        view.palette = "Category10"
        view.folders = ["mouse_03", "mouse_01"]

        assert view.colors() == {"mouse_03": "#1f77b4", "mouse_01": "#ff7f0e"}

    def test_overlay_draws_each_folders_mean(self, view):
        overlay = view.plot()

        curves = overlay.traverse(lambda element: element, [hv.Curve])
        assert [curve.label for curve in curves] == ["mouse_01", "mouse_02", "mouse_03"]
        np.testing.assert_array_equal(curves[1].dimension_values("y"), [3.0, 4.0, 5.0])
        np.testing.assert_array_equal(curves[1].dimension_values(0), [-1.0, 0.0, 1.0])

    def test_overlay_draws_each_folders_standard_error(self, view):
        spreads = view.plot().traverse(lambda element: element, [hv.Spread])

        np.testing.assert_array_equal(spreads[2].dimension_values("yerr"), [0.5, 0.5, 0.5])

    def test_side_by_side_draws_one_titled_panel_per_folder(self, view):
        view.layout = SIDE_BY_SIDE

        layout = view.plot()

        assert isinstance(layout, hv.Layout)
        assert [panel.opts.get().kwargs["title"] for panel in layout] == ["mouse_01", "mouse_02", "mouse_03"]

    def test_overlay_height_is_fixed(self, view):
        assert view.plot_height() == OVERLAY_HEIGHT

    def test_side_by_side_height_grows_one_row_per_three_folders(self, output_folders, make_psth_output_folder):
        mouse_04 = make_psth_output_folder("mouse_04/output_1", events=["reward"], mean=[0.0, 0.0, 0.0])
        view = AcrossRunsView(
            output_folders=[
                *output_folders,
                OutputFolder(path=str(mouse_04), label="mouse_04", events=["reward"], available_metrics=["z_score"]),
            ]
        )
        view.layout = SIDE_BY_SIDE

        assert view.plot_height() == 520
        view.folders = ["mouse_01", "mouse_02", "mouse_03"]
        assert view.plot_height() == 260

    def test_no_folder_chosen_draws_an_empty_plot(self, view):
        view.folders = []

        assert len(view.plot()) == 0


class TestBuildAcrossRunsView:
    def test_toolbar_fields(self, output_folders, panel_extension):
        page = build_across_runs_view(output_folders=output_folders)

        assert field_labels(page) == ["Metric", "Event", "Layout", "Palette", "Output Folders"]

    def test_folders_without_psth_results_are_left_out(self, output_folders, panel_extension):
        tonic_only = OutputFolder(path="unused", label="tonic_only", events=[], available_metrics=[])

        page = build_across_runs_view(output_folders=[*output_folders, tonic_only])

        (picker,) = page.select(lambda widget: widget.__class__.__name__ == "CrossSelector")
        assert list(picker.options) == ["mouse_01", "mouse_02", "mouse_03"]
