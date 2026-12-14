import re

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest

from guppy.analysis.standard_io import write_tonic_to_hdf5
from guppy.frontend.plot_card import toolbar_field
from guppy.frontend.tonic_epochs import (
    TonicEpochConfig,
    TonicResultsView,
    build_tonic_epoch_page,
    build_tonic_results_view,
    epoch_color,
)
from guppy.utils._hdf5_io import write_hdf5
from guppy.utils.completed_steps import read_completed_steps


@pytest.fixture
def run_folder(tmp_path):
    """A run folder, which is what the tonic pages are always pointed at."""
    folder = tmp_path / "session_a" / "output_1"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def site_traces():
    timestamps = np.arange(0.0, 11.0, 1.0)
    return {
        "DMS": {"x": timestamps, "y_zscore": timestamps.copy(), "y_dff": timestamps / 10.0},
        "DLS": {"x": timestamps, "y_zscore": timestamps.copy() * 2, "y_dff": timestamps / 5.0},
    }


class TestTonicEpochConfig:
    @pytest.fixture
    def config(self, panel_extension, run_folder, site_traces):
        config = TonicEpochConfig(str(run_folder), site_traces, run_folders=[str(run_folder)], run_field=pn.Column())
        # Adding, removing, and the live preview act on the selected site; pin it so the
        # tests do not depend on dict iteration order.
        config.site_select.value = "DMS"
        return config

    def test_toolbar_holds_the_run_and_recording_site(self, config):
        run_field, site_field = config.widget[1]
        assert site_field[1][0] is config.site_select
        assert site_field[0].object.split(">")[1].split("<")[0] == "Recording Site"

    def test_epochs_render_under_column_headings(self, config):
        config.set_epochs("DMS", [("baseline", 1.0, 3.0)])

        heading = config.rows_container.objects[0]
        assert [item.object for item in heading[:3]] == [
            "<div style='font-size: 12px; font-weight: 600; color: #6C757D;'>Label</div>",
            "<div style='font-size: 12px; font-weight: 600; color: #6C757D;'>Start (s)</div>",
            "<div style='font-size: 12px; font-weight: 600; color: #6C757D;'>End (s)</div>",
        ]

    def test_starts_with_no_epoch_windows(self, config, run_folder):
        assert config.epochs_for("DMS") == []
        assert config.epochs_for("DLS") == []

    def test_reloads_epoch_windows_saved_on_disk(self, panel_extension, run_folder, site_traces):
        pd.DataFrame({"label": ["baseline"], "start": [0.0], "end": [2.0]}).to_csv(
            run_folder / "tonic_epochs_DMS.csv", index=False
        )

        config = TonicEpochConfig(str(run_folder), site_traces, run_folders=[str(run_folder)], run_field=pn.Column())

        assert config.epochs_for("DMS") == [("baseline", 0.0, 2.0)]
        assert config.epochs_for("DLS") == []

    def test_save_writes_csv_only_for_sites_with_windows(self, config, run_folder):
        config.set_epochs("DMS", [("baseline", 0.0, 2.0), ("post", 8.0, 10.0)])

        config.save()

        saved = pd.read_csv(run_folder / "tonic_epochs_DMS.csv")
        expected = pd.DataFrame({"label": ["baseline", "post"], "start": [0.0, 8.0], "end": [2.0, 10.0]})
        pd.testing.assert_frame_equal(saved, expected)

        # DLS was left empty, so no file is written for it.
        assert not (run_folder / "tonic_epochs_DLS.csv").exists()
        assert not (run_folder / "tonic_DLS.h5").exists()

    def test_save_also_computes_the_per_epoch_means(self, config, run_folder):
        """Saving is the whole step — no later preprocessing pass produces the means."""
        config.set_epochs("DMS", [("baseline", 0.0, 2.0), ("post", 8.0, 10.0)])

        config.save()

        means = pd.read_hdf(run_folder / "tonic_DMS.h5", key="df")
        # The DMS z-score trace is the timestamps themselves (0..10 by 1), and dF/F is
        # that over 10, so [0, 2] averages to 1.0 / 0.1 and [8, 10] to 9.0 / 0.9.
        assert list(means.index) == ["baseline", "post"]
        assert means.loc["baseline", "mean_zscore"] == pytest.approx(1.0)
        assert means.loc["baseline", "mean_dff"] == pytest.approx(0.1)
        assert means.loc["post", "mean_zscore"] == pytest.approx(9.0)
        assert means.loc["post", "mean_dff"] == pytest.approx(0.9)

    def test_blank_row_is_not_saved(self, config, run_folder):
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])
        config.add_epoch_row()

        config.save()

        saved = pd.read_csv(run_folder / "tonic_epochs_DMS.csv")
        pd.testing.assert_frame_equal(saved, pd.DataFrame({"label": ["baseline"], "start": [0.0], "end": [2.0]}))

    def test_clearing_a_sites_rows_removes_its_saved_files(self, config, run_folder):
        """Save reflects the page, so a site cleared of windows drops out of the results."""
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])
        config.save()
        assert (run_folder / "tonic_epochs_DMS.csv").exists()
        assert (run_folder / "tonic_DMS.h5").exists()

        config.set_epochs("DMS", [])
        config.save()

        assert not (run_folder / "tonic_epochs_DMS.csv").exists()
        assert not (run_folder / "tonic_DMS.h5").exists()

    def test_saving_a_site_that_never_had_windows_is_a_no_op(self, config, run_folder):
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])

        config.save()

        # DLS was never populated, so there is nothing of its own to remove and the
        # cleanup must not disturb the site that was saved.
        assert not (run_folder / "tonic_epochs_DLS.csv").exists()
        assert (run_folder / "tonic_epochs_DMS.csv").exists()

    def test_removing_a_row_drops_its_window(self, config, run_folder):
        config.set_epochs("DMS", [("baseline", 0.0, 2.0), ("post", 8.0, 10.0)])

        config._remove_row(config.site_to_rows["DMS"][0])

        assert config.epochs_for("DMS") == [("post", 8.0, 10.0)]

    def test_save_raises_on_window_not_overlapping_recording(self, config, run_folder):
        # site traces span t in [0, 10]; a [15, 20] window overlaps nothing -> reject early,
        # before any file is written, so the worker never sees an invalid epoch.
        config.set_epochs("DMS", [("late", 15.0, 20.0)])
        with pytest.raises(ValueError, match="does not overlap"):
            config.save()
        assert not (run_folder / "tonic_epochs_DMS.csv").exists()

    def test_on_save_swallows_validation_error_without_writing(self, config, run_folder):
        config.set_epochs("DMS", [("late", 15.0, 20.0)])
        # _on_save catches the ValueError (surfacing it as a notification when served)
        # instead of propagating; no file is written.
        config._on_save(None)
        assert not (run_folder / "tonic_epochs_DMS.csv").exists()

    def test_apply_to_all_replicates_current_sites_windows(self, config, run_folder):
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])

        config.apply_epochs_to_all_sites()

        assert config.epochs_for("DLS") == [("baseline", 0.0, 2.0)]

    def test_each_epoch_window_is_shaded_in_its_own_color(self, config):
        config.set_epochs("DMS", [("baseline", 0.0, 2.0), ("drug", 4.0, 6.0), ("washout", 8.0, 10.0)])

        assert config.spans_pipe.data == [(0.0, 2.0, "#6E56CF"), (4.0, 6.0, "#1F7FC4"), (8.0, 10.0, "#14A39A")]

    def test_editing_a_bound_repaints_the_spans_without_rebuilding_the_plot(self, config, run_folder):
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])
        plot = config.plot_pane.object

        config.site_to_rows["DMS"][0].end_input.value = 4.0

        # The first epoch takes the first epoch color, violet.
        assert config.spans_pipe.data == [(0.0, 4.0, "#6E56CF")]
        # The traces are density-shaded server-side, so a bound edit must not re-aggregate them.
        assert config.plot_pane.object is plot


def _write_preprocessed_site(filepath, site, *, end):
    """Write one recording site's Step-3 outputs over ``t = 0, 1, ..., end``, with z-score = t and dF/F = t / 10."""
    timestamps = np.arange(0.0, end + 1.0, 1.0)
    write_hdf5(timestamps, "timeCorrection_" + site, str(filepath), "timestampNew")
    write_hdf5(timestamps.copy(), "z_score_" + site, str(filepath), "data")
    write_hdf5(timestamps / 10.0, "dff_" + site, str(filepath), "data")


class TestSaveToAllRuns:
    @pytest.fixture
    def other_run_folder(self, tmp_path):
        """A second session's run that records the same two sites, for 20 s."""
        folder = tmp_path / "session_b" / "output_1"
        folder.mkdir(parents=True)
        _write_preprocessed_site(folder, "DMS", end=20.0)
        _write_preprocessed_site(folder, "DLS", end=20.0)
        return folder

    @pytest.fixture
    def config(self, panel_extension, run_folder, other_run_folder, site_traces):
        config = TonicEpochConfig(
            str(run_folder),
            site_traces,
            run_folders=[str(run_folder), str(other_run_folder)],
            run_field=pn.Column(),
        )
        config.site_select.value = "DMS"
        return config

    def test_button_is_hidden_when_the_page_offers_one_run(self, panel_extension, run_folder, site_traces):
        config = TonicEpochConfig(str(run_folder), site_traces, run_folders=[str(run_folder)], run_field=pn.Column())

        assert config.save_to_all_runs_button.visible is False

    def test_button_is_shown_when_the_page_offers_several_runs(self, config):
        assert config.save_to_all_runs_button.visible is True

    def test_page_over_several_runs_offers_the_button(self, panel_extension, run_folder, other_run_folder):
        _write_preprocessed_site(run_folder, "DMS", end=10.0)

        page = build_tonic_epoch_page(run_folders=[str(run_folder), str(other_run_folder)])

        [button] = [button for button in page.select(pn.widgets.Button) if button.name == "Save to All Runs"]
        assert button.visible is True

    def test_writes_each_sites_windows_and_means_into_the_other_run(self, config, run_folder, other_run_folder):
        config.set_epochs("DMS", [("baseline", 0.0, 2.0), ("post", 8.0, 10.0)])
        config.set_epochs("DLS", [("baseline", 4.0, 6.0)])

        config.save_to_all_runs()

        expected_dms = pd.DataFrame({"label": ["baseline", "post"], "start": [0.0, 8.0], "end": [2.0, 10.0]})
        expected_dls = pd.DataFrame({"label": ["baseline"], "start": [4.0], "end": [6.0]})
        for folder in (run_folder, other_run_folder):
            pd.testing.assert_frame_equal(pd.read_csv(folder / "tonic_epochs_DMS.csv"), expected_dms)
            pd.testing.assert_frame_equal(pd.read_csv(folder / "tonic_epochs_DLS.csv"), expected_dls)

        # The other run's own traces are averaged: its z-score is t and dF/F is t / 10 on
        # both sites, so [0, 2] -> 1.0 / 0.1, [8, 10] -> 9.0 / 0.9, and [4, 6] -> 5.0 / 0.5.
        dms_means = pd.read_hdf(other_run_folder / "tonic_DMS.h5", key="df")
        np.testing.assert_allclose(dms_means["mean_zscore"], [1.0, 9.0])
        np.testing.assert_allclose(dms_means["mean_dff"], [0.1, 0.9])
        dls_means = pd.read_hdf(other_run_folder / "tonic_DLS.h5", key="df")
        np.testing.assert_allclose(dls_means["mean_zscore"], [5.0])
        np.testing.assert_allclose(dls_means["mean_dff"], [0.5])

    def test_records_the_step_in_every_run_written(self, config, run_folder, other_run_folder):
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])

        config.save_to_all_runs()

        assert "tonic_analysis" in read_completed_steps(folder=str(run_folder))
        assert "tonic_analysis" in read_completed_steps(folder=str(other_run_folder))

    def test_a_site_cleared_here_is_cleared_in_the_other_run(self, config, other_run_folder):
        pd.DataFrame({"label": ["old"], "start": [1.0], "end": [3.0]}).to_csv(
            other_run_folder / "tonic_epochs_DLS.csv", index=False
        )
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])

        config.save_to_all_runs()

        assert not (other_run_folder / "tonic_epochs_DLS.csv").exists()

    def test_other_runs_sites_absent_here_are_left_alone(self, panel_extension, tmp_path, run_folder, site_traces):
        other_run_folder = tmp_path / "session_c" / "output_1"
        other_run_folder.mkdir(parents=True)
        _write_preprocessed_site(other_run_folder, "DMS", end=10.0)
        _write_preprocessed_site(other_run_folder, "VTA", end=10.0)
        own_windows = pd.DataFrame({"label": ["own"], "start": [1.0], "end": [3.0]})
        own_windows.to_csv(other_run_folder / "tonic_epochs_VTA.csv", index=False)
        config = TonicEpochConfig(
            str(run_folder), site_traces, run_folders=[str(run_folder), str(other_run_folder)], run_field=pn.Column()
        )
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])

        config.save_to_all_runs()

        pd.testing.assert_frame_equal(pd.read_csv(other_run_folder / "tonic_epochs_VTA.csv"), own_windows)
        pd.testing.assert_frame_equal(
            pd.read_csv(other_run_folder / "tonic_epochs_DMS.csv"),
            pd.DataFrame({"label": ["baseline"], "start": [0.0], "end": [2.0]}),
        )

    def test_returns_runs_that_share_no_site(self, panel_extension, tmp_path, run_folder, site_traces):
        unmatched_run_folder = tmp_path / "session_d" / "output_1"
        unmatched_run_folder.mkdir(parents=True)
        _write_preprocessed_site(unmatched_run_folder, "VTA", end=10.0)
        config = TonicEpochConfig(
            str(run_folder),
            site_traces,
            run_folders=[str(run_folder), str(unmatched_run_folder)],
            run_field=pn.Column(),
        )
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])

        unmatched_runs = config.save_to_all_runs()

        assert unmatched_runs == [str(unmatched_run_folder)]
        assert not (unmatched_run_folder / "tonic_epochs_VTA.csv").exists()
        assert "tonic_analysis" not in read_completed_steps(folder=str(unmatched_run_folder))

    def test_runs_sharing_no_site_are_listed_on_the_page(self, panel_extension, tmp_path, run_folder, site_traces):
        unmatched_run_folders = []
        for session in ("session_f", "session_g"):
            folder = tmp_path / session / "output_1"
            folder.mkdir(parents=True)
            _write_preprocessed_site(folder, "VTA", end=10.0)
            unmatched_run_folders.append(str(folder))
        config = TonicEpochConfig(
            str(run_folder),
            site_traces,
            run_folders=[str(run_folder)] + unmatched_run_folders,
            run_field=pn.Column(),
        )
        assert config.unmatched_runs_panel.visible is False
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])

        config._on_save_to_all_runs(None)

        assert config.unmatched_runs_panel.visible is True
        panel_html = config.unmatched_runs_panel.object
        assert "2 runs left unchanged" in panel_html
        # This run's sites are shown as tags, and each skipped run by its Run Folder label.
        assert ">DMS</code>" in panel_html
        assert ">DLS</code>" in panel_html
        assert ">session_f/output_1</li>" in panel_html
        assert ">session_g/output_1</li>" in panel_html

    def test_unmatched_runs_note_hides_once_every_run_matches(self, panel_extension, tmp_path, run_folder, site_traces):
        other_run_folder = tmp_path / "session_h" / "output_1"
        other_run_folder.mkdir(parents=True)
        _write_preprocessed_site(other_run_folder, "VTA", end=10.0)
        config = TonicEpochConfig(
            str(run_folder), site_traces, run_folders=[str(run_folder), str(other_run_folder)], run_field=pn.Column()
        )
        config.set_epochs("DMS", [("baseline", 0.0, 2.0)])
        config._on_save_to_all_runs(None)
        assert config.unmatched_runs_panel.visible is True

        _write_preprocessed_site(other_run_folder, "DMS", end=10.0)
        config._on_save_to_all_runs(None)

        assert config.unmatched_runs_panel.visible is False
        assert config.unmatched_runs_panel.object == ""

    def test_a_window_outside_another_runs_recording_writes_nothing(
        self, panel_extension, tmp_path, run_folder, site_traces
    ):
        short_run_folder = tmp_path / "session_e" / "output_1"
        short_run_folder.mkdir(parents=True)
        _write_preprocessed_site(short_run_folder, "DMS", end=5.0)
        config = TonicEpochConfig(
            str(run_folder), site_traces, run_folders=[str(run_folder), str(short_run_folder)], run_field=pn.Column()
        )
        # [8, 10] fits this run's 0-10 s recording but not the other run's 0-5 s one.
        config.set_epochs("DMS", [("post", 8.0, 10.0)])

        with pytest.raises(ValueError, match=re.escape(f"In run {short_run_folder}: epoch 'post' window")):
            config.save_to_all_runs()

        assert not (run_folder / "tonic_epochs_DMS.csv").exists()
        assert not (short_run_folder / "tonic_epochs_DMS.csv").exists()


class TestEpochColor:
    def test_epochs_take_the_logo_gradient_in_order_and_wrap_after_four(self):
        assert [epoch_color(index) for index in range(5)] == ["#6E56CF", "#1F7FC4", "#14A39A", "#9BC53D", "#6E56CF"]


def _write_tonic_results(filepath, site):
    timestamps = np.arange(0.0, 11.0, 1.0)
    write_hdf5(timestamps, "timeCorrection_" + site, str(filepath), "timestampNew")
    write_hdf5(timestamps.copy(), "z_score_" + site, str(filepath), "data")
    write_hdf5(timestamps / 10.0, "dff_" + site, str(filepath), "data")
    pd.DataFrame({"label": ["baseline", "post"], "start": [0.0, 8.0], "end": [2.0, 10.0]}).to_csv(
        filepath / f"tonic_epochs_{site}.csv", index=False
    )
    write_tonic_to_hdf5(
        str(filepath),
        pd.DataFrame(
            {"mean_zscore": [1.0, 9.0], "mean_dff": [0.1, 0.9]},
            index=pd.Index(["baseline", "post"], name="epoch"),
        ),
        site,
    )


class TestTonicResultsView:
    def test_build_returns_note_when_no_results(self, panel_extension, run_folder):
        panel_column = build_tonic_results_view(str(run_folder))
        markdown = panel_column.objects[0]
        assert "No tonic" in markdown.object

    def test_a_leading_field_opens_the_toolbar(self, panel_extension, run_folder):
        _write_tonic_results(run_folder, "DMS")
        leading_field = toolbar_field("Output Folder", pn.widgets.TextInput())

        result = build_tonic_results_view(str(run_folder), run_fields=[leading_field])

        assert result.select(pn.FlexBox)[0][0] is leading_field

    def test_a_leading_field_sits_above_the_empty_state_note(self, panel_extension, run_folder):
        leading_field = toolbar_field("Output Folder", pn.widgets.TextInput())

        result = build_tonic_results_view(str(run_folder), run_fields=[leading_field])

        assert result.select(pn.FlexBox)[0][0] is leading_field
        assert len(result.select(pn.pane.Markdown)) == 1

    def test_diff_table_is_relative_to_selected_baseline(self, panel_extension, run_folder):
        _write_tonic_results(run_folder, "DMS")
        view = TonicResultsView(str(run_folder))

        table = view.table_pane.object
        # Baseline defaults to the first epoch ("baseline"), so its diff is 0 and
        # "post" carries the full step: 9.0 - 1.0 = 8.0 in z-score, 0.8 in dF/F.
        assert table.loc["baseline", "diff_zscore"] == 0.0
        assert table.loc["post", "diff_zscore"] == pytest.approx(8.0)
        assert table.loc["post", "diff_dff"] == pytest.approx(0.8)

        # Re-baselining on "post" flips the sign of the baseline row's diff.
        view.baseline_select.value = "post"
        rebased = view.table_pane.object
        assert rebased.loc["baseline", "diff_zscore"] == pytest.approx(-8.0)
        assert rebased.loc["post", "diff_zscore"] == 0.0

    def test_bars_plot_the_change_from_baseline_not_the_absolute_means(self, panel_extension, run_folder):
        _write_tonic_results(run_folder, "DMS")
        view = TonicResultsView(str(run_folder))

        bars = view.bars_pane.object
        # One panel for z-score, one for dF/F — the two differ by an order of magnitude,
        # so a shared axis would flatten the dF/F bars.
        assert len(bars) == 2

        zscore_bars = bars[0].Bars.I
        assert list(zscore_bars.dimension_values("Epoch")) == ["baseline", "post"]
        # Means are 1.0 and 9.0; against the default "baseline" epoch the bars carry the
        # change, so the reference epoch sits at zero and "post" carries the full step.
        np.testing.assert_allclose(zscore_bars.dimension_values("Δ Mean Z-Score"), [0.0, 8.0])

        dff_bars = bars[1].Bars.I
        np.testing.assert_allclose(dff_bars.dimension_values("Δ Mean ΔF/F"), [0.0, 0.8])

    def test_each_epoch_bar_matches_its_window_color(self, panel_extension, run_folder):
        _write_tonic_results(run_folder, "DMS")
        view = TonicResultsView(str(run_folder))

        zscore_bars = view.bars_pane.object[0].Bars.I
        bar_colors = hv.Store.lookup_options("bokeh", zscore_bars, "style").kwargs["color"].apply(zscore_bars)

        assert list(bar_colors) == ["#6E56CF", "#1F7FC4"]
        assert view.spans_pipe.data == [(0.0, 2.0, "#6E56CF"), (8.0, 10.0, "#1F7FC4")]

    def test_bars_rebase_when_the_baseline_epoch_changes(self, panel_extension, run_folder):
        _write_tonic_results(run_folder, "DMS")
        view = TonicResultsView(str(run_folder))

        view.baseline_select.value = "post"

        # Re-basing on "post" puts it at zero and sends "baseline" negative by the step.
        zscore_bars = view.bars_pane.object[0].Bars.I
        np.testing.assert_allclose(zscore_bars.dimension_values("Δ Mean Z-Score"), [-8.0, 0.0])
        assert view.bars_pane.object[0].Bars.I.kdims[0].name == "Epoch"

    def test_bars_mark_no_change_at_zero(self, panel_extension, run_folder):
        _write_tonic_results(run_folder, "DMS")
        view = TonicResultsView(str(run_folder))

        # Bars run either side of zero, so the dashed line is pinned to no-change
        # regardless of which epoch is the baseline.
        assert view.bars_pane.object[0].HLine.I.data == pytest.approx(0.0)
        view.baseline_select.value = "post"
        assert view.bars_pane.object[0].HLine.I.data == pytest.approx(0.0)
