"""Panel page for defining tonic/basal analysis epoch windows.

Tonic analysis averages the preprocessed z-score / dF/F trace over user-defined
absolute-time windows. Because injection timing can differ per recording site
(e.g. an ICV injection reaches sites at different times), windows are defined
per recording site. This page shows each site's z-score and dF/F traces with the
current windows shaded, plus one editable ``(label, start, end)`` row per window.
Saving averages the traces over the windows and writes both the definitions
(``tonic_epochs_<site>.csv``) and the per-epoch means (``tonic_<site>.h5``).
"""

import html
import logging
from collections.abc import Callable
from pathlib import Path

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn

from .artifact_removal import build_run_folder_page
from .plot_card import CONTROL_MARGIN, plot_page, toolbar_field
from .row_controls import column_heading, delete_row_button
from .typography import (
    BODY_SIZE,
    HEADING_SIZE,
    INK,
    MONOSPACE_FAMILY,
    MONOSPACE_SCALE,
    SECONDARY_INK,
    SEMIBOLD,
    SMALL_SIZE,
)
from ..analysis.io_utils import read_hdf5, recording_site_from_preprocessed_label
from ..analysis.standard_io import (
    read_tonic_epochs,
    remove_tonic_results,
    write_tonic_to_hdf5,
)
from ..analysis.tonic import (
    TONIC_EPOCH_COLUMNS,
    compute_tonic_means,
    validate_tonic_epochs,
)
from ..utils.completed_steps import record_step_completion
from ..utils.utils import relative_output_labels
from ..visualization.palette import AMBER, EPOCH_COLORS, REFERENCE_LINE
from ..visualization.preprocessing import build_stacked_traces, make_spans_pipe

pn.extension(notifications=True)
hv.extension("bokeh")

logger = logging.getLogger(__name__)

# Seconds per arrow-key press on a window bound, for nudging an edge into place.
_NUDGE_STEP = 0.1
_LABEL_WIDTH = 160
_INPUT_WIDTH = 110

_INSTRUCTIONS = (
    "Define named epoch windows for each recording site: enter a label and the start and "
    "end time (seconds) of each window, and the shaded spans update to match. Use "
    "**Apply to All Recording Sites** when the injection is systemic.\n\n"
    "Click **Save** to compute and store each window's mean z-score and ΔF/F; the results "
    "appear on the Tonic tab of the visualization. Clearing a site's windows drops it from "
    "the results. When every session follows the same protocol, **Save to All Runs** also "
    "writes each site's windows to the same-named site in every other run on this page."
)

_NO_WINDOWS_HINT = "_No epoch windows defined — this recording site will not appear in the results._"

# Bar hues for the results view: the baseline epoch is the reference the others read against.
_ZERO_LINE_COLOR = REFERENCE_LINE

_BASELINE_HINT = (
    "Bars show each epoch's **change from the baseline epoch**, which sits at zero by "
    "definition. Bars above the dashed line rose relative to baseline, bars below it fell. "
    "The absolute means these are taken from are in the table."
)


def load_site_traces(filepath: str) -> dict[str, dict[str, np.ndarray]]:
    """Load the preprocessed z-score / dF/F traces for every recording site in a run folder.

    Parameters
    ----------
    filepath : str
        Session output (run) directory containing ``z_score_*`` / ``dff_*`` files.

    Returns
    -------
    dict
        Mapping recording-site name → ``{"x", "y_zscore", "y_dff"}`` arrays.
    """
    site_traces: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(Path(filepath).glob("z_score_*")):
        basename = path.name.split(".")[0]
        site = recording_site_from_preprocessed_label(basename)
        site_traces[site] = {
            "x": np.asarray(read_hdf5("timeCorrection_" + site, filepath, "timestampNew")).ravel(),
            "y_zscore": np.asarray(read_hdf5("", path, "data")).ravel(),
            "y_dff": np.asarray(read_hdf5("", Path(filepath) / ("dff_" + site + ".hdf5"), "data")).ravel(),
        }
    return site_traces


def _saved_epoch_windows(filepath: str, site: str) -> list[tuple[str, float, float]]:
    """Re-read the epoch windows saved on disk for one recording site."""
    epochs = read_tonic_epochs(filepath, site)
    if epochs.empty:
        return []
    return [(str(row["label"]), float(row["start"]), float(row["end"])) for _, row in epochs.iterrows()]


def validated_epoch_frames(
    *, site_traces: dict[str, dict[str, np.ndarray]], site_to_epochs: dict[str, list[tuple[str, float, float]]]
) -> dict[str, pd.DataFrame]:
    """Check each site's epoch windows against that site's own timespan.

    Parameters
    ----------
    site_traces : dict
        Mapping recording-site name → ``{"x", "y_zscore", "y_dff"}`` arrays, as from
        :func:`load_site_traces`.
    site_to_epochs : dict
        Mapping recording-site name → its ``(label, start, end)`` windows. A site mapped
        to an empty list is left out of the result.

    Returns
    -------
    dict
        Mapping recording-site name → its windows as a ``label``/``start``/``end`` DataFrame,
        for every site that has at least one window.

    Raises
    ------
    ValueError
        If any window is unusable for its site's recording.
    """
    site_to_frame = {}
    for site, epochs in site_to_epochs.items():
        if not epochs:
            continue
        frame = pd.DataFrame(epochs, columns=TONIC_EPOCH_COLUMNS)
        timestamps = site_traces[site]["x"]
        validate_tonic_epochs(frame, float(timestamps[0]), float(timestamps[-1]))
        site_to_frame[site] = frame
    return site_to_frame


def write_tonic_results(
    *,
    filepath: str,
    site_traces: dict[str, dict[str, np.ndarray]],
    sites: list[str],
    site_to_frame: dict[str, pd.DataFrame],
) -> None:
    """Write the epoch windows and their means for the given recording sites of one run folder.

    Parameters
    ----------
    filepath : str
        Session output (run) directory.
    site_traces : dict
        Mapping recording-site name → ``{"x", "y_zscore", "y_dff"}`` arrays.
    sites : list of str
        Recording sites to update. A site absent from ``site_to_frame`` has its saved
        windows and means removed; sites not listed are left as they are.
    site_to_frame : dict
        Validated windows per site, as from :func:`validated_epoch_frames`.
    """
    for site in sites:
        if site not in site_to_frame:
            remove_tonic_results(filepath, site)
    for site, frame in site_to_frame.items():
        frame.to_csv(Path(filepath) / ("tonic_epochs_" + site + ".csv"), index=False)
        trace = site_traces[site]
        write_tonic_to_hdf5(
            filepath,
            compute_tonic_means(trace["y_zscore"], trace["y_dff"], trace["x"], frame),
            site,
        )
        logger.info("Saved %s tonic epoch(s) and means for recording site %s in %s.", len(frame), site, filepath)


def epoch_color(index: int) -> str:
    """Return the color of the epoch at ``index`` in a site's list of epochs, for its window and its bar."""
    return EPOCH_COLORS[index % len(EPOCH_COLORS)]


class TonicEpochRow:
    """One epoch window: a label, a start bound, an end bound, and a delete button.

    The bounds are numeric inputs limited to the recording timespan, so an edge can be
    nudged with the arrow keys. The limits are a browser-side guardrail only — a value
    set programmatically is not clamped, so callers still validate before saving.
    """

    def __init__(
        self,
        *,
        label: str,
        start: float | None,
        end: float | None,
        span: tuple[float, float],
        on_change: Callable[[], None],
        on_remove: Callable[["TonicEpochRow"], None],
    ) -> None:
        low, high = span
        self.label_input = pn.widgets.TextInput(value=label, width=_LABEL_WIDTH)
        self.start_input = pn.widgets.FloatInput(value=start, start=low, end=high, step=_NUDGE_STEP, width=_INPUT_WIDTH)
        self.end_input = pn.widgets.FloatInput(value=end, start=low, end=high, step=_NUDGE_STEP, width=_INPUT_WIDTH)
        self.remove_button = delete_row_button(description="Delete this epoch")

        self.start_input.param.watch(lambda event: on_change(), "value")
        self.end_input.param.watch(lambda event: on_change(), "value")
        self.remove_button.on_click(lambda event: on_remove(self))

        self.widget = pn.Row(
            self.label_input,
            self.start_input,
            self.end_input,
            self.remove_button,
            align="center",
            margin=(0, 0, 4, 0),
        )

    @property
    def epoch(self) -> tuple[str, float, float] | None:
        """The ``(label, start, end)`` window, or None while a bound is still blank."""
        if self.start_input.value is None or self.end_input.value is None:
            return None
        return self.label_input.value, float(self.start_input.value), float(self.end_input.value)

    @property
    def window(self) -> tuple[float, float] | None:
        """The ``(start, end)`` bounds used for shading, or None while a bound is blank."""
        epoch = self.epoch
        return None if epoch is None else (epoch[1], epoch[2])


class TonicEpochConfig:
    """Interactive epoch-definition page for one run folder across all recording sites.

    Shows the selected site's z-score and dF/F traces with the current epoch windows
    shaded, one editable row per window, and an "apply to all recording sites" button.
    On save, writes each site's windows and their per-epoch means. When the page offers
    more than one run folder, a "save to all runs" button also writes each site's windows
    to the same-named site in every other run folder.
    """

    def __init__(
        self,
        filepath: str,
        site_traces: dict[str, dict[str, np.ndarray]],
        *,
        run_folders: list[str],
        run_field: pn.viewable.Viewable,
        on_saved: Callable[[], None] | None = None,
    ) -> None:
        self.filepath = filepath
        self.other_run_folders = [str(folder) for folder in run_folders if str(folder) != str(filepath)]
        self.site_traces = site_traces
        self.on_saved = on_saved
        self.sites = list(site_traces.keys())

        self.site_to_rows: dict[str, list[TonicEpochRow]] = {
            site: [
                self._build_row(site, label, start, end) for label, start, end in _saved_epoch_windows(filepath, site)
            ]
            for site in self.sites
        }

        self.site_select = pn.widgets.Select(options=self.sites, value=self.sites[0], width=220, margin=CONTROL_MARGIN)
        self.add_row_button = pn.widgets.Button(name="Add Epoch", button_type="default", icon="plus")
        self.apply_to_all_button = pn.widgets.Button(name="Apply to All Recording Sites", button_type="default")
        self.save_button = pn.widgets.Button(name="Save", button_type="primary")
        self.save_to_all_runs_button = pn.widgets.Button(
            name="Save to All Runs", button_type="default", visible=bool(self.other_run_folders)
        )

        self.spans_pipe = make_spans_pipe(windows=self.colored_windows_for(self.sites[0]))
        self.plot_pane = pn.pane.HoloViews(self._make_plot(), sizing_mode="stretch_width")
        self.rows_container = pn.Column()
        self._render_rows()
        # A long project can leave dozens of runs unmatched, so they are listed on the page,
        # where the list can scroll, and the notification only counts them.
        self.unmatched_runs_panel = pn.pane.HTML(sizing_mode="stretch_width", visible=False, margin=(12, 5, 5, 5))

        self.site_select.param.watch(self._on_site_change, "value")
        self.add_row_button.on_click(lambda event: self.add_epoch_row())
        self.apply_to_all_button.on_click(lambda event: self.apply_epochs_to_all_sites())
        self.save_button.on_click(self._on_save)
        self.save_to_all_runs_button.on_click(self._on_save_to_all_runs)

        self.widget = plot_page(
            note=_INSTRUCTIONS,
            fields=[run_field, toolbar_field("Recording Site", self.site_select)],
            body=[
                self.plot_pane,
                self.rows_container,
                pn.Row(self.add_row_button, self.apply_to_all_button),
                pn.Row(self.save_button, self.save_to_all_runs_button),
                self.unmatched_runs_panel,
            ],
        )

    def _build_row(self, site: str, label: str, start: float | None, end: float | None) -> TonicEpochRow:
        timestamps = self.site_traces[site]["x"]
        return TonicEpochRow(
            label=label,
            start=start,
            end=end,
            span=(float(timestamps[0]), float(timestamps[-1])),
            on_change=self.refresh_spans,
            on_remove=self._remove_row,
        )

    def _column_header(self) -> pn.Row:
        return pn.Row(
            column_heading(text="Label", width=_LABEL_WIDTH),
            column_heading(text="Start (s)", width=_INPUT_WIDTH),
            column_heading(text="End (s)", width=_INPUT_WIDTH),
            pn.Spacer(width=40),
            margin=(0, 0, 2, 0),
        )

    def _render_rows(self) -> None:
        rows = self.site_to_rows[self.site_select.value]
        if not rows:
            self.rows_container[:] = [pn.pane.Markdown(_NO_WINDOWS_HINT)]
            return
        self.rows_container[:] = [self._column_header()] + [row.widget for row in rows]

    def epochs_for(self, site: str) -> list[tuple[str, float, float]]:
        """The fully-entered epoch windows defined for one recording site."""
        return [row.epoch for row in self.site_to_rows[site] if row.epoch is not None]

    def windows_for(self, site: str) -> list[tuple[float, float]]:
        """The ``(start, end)`` bounds of one recording site's fully-entered windows."""
        return [row.window for row in self.site_to_rows[site] if row.window is not None]

    def colored_windows_for(self, site: str) -> list[tuple[float, float, str]]:
        """The ``(start, end, color)`` of one recording site's fully-entered windows, colored by row."""
        return [
            (*row.window, epoch_color(index))
            for index, row in enumerate(self.site_to_rows[site])
            if row.window is not None
        ]

    def set_epochs(self, site: str, epochs: list[tuple[str, float, float]]) -> None:
        """Replace one recording site's epoch windows."""
        self.site_to_rows[site] = [self._build_row(site, label, start, end) for label, start, end in epochs]
        if site == self.site_select.value:
            self._render_rows()
        self.refresh_spans()

    def refresh_spans(self) -> None:
        """Repaint the shaded spans from the current rows, leaving the traces untouched."""
        self.spans_pipe.send(self.colored_windows_for(self.site_select.value))

    def add_epoch_row(self) -> None:
        """Append a blank epoch window to the selected site."""
        site = self.site_select.value
        self.site_to_rows[site].append(self._build_row(site, "", None, None))
        self._render_rows()

    def apply_epochs_to_all_sites(self) -> None:
        """Copy the selected site's epoch windows into every other recording site."""
        epochs = self.epochs_for(self.site_select.value)
        for site in self.sites:
            if site != self.site_select.value:
                self.set_epochs(site, epochs)

    def _site_to_epochs(self) -> dict[str, list[tuple[str, float, float]]]:
        return {site: self.epochs_for(site) for site in self.sites}

    def save(self) -> None:
        """Write each site's epoch windows and their means, to match what the page now shows.

        Every site's windows are validated (against that site's own timespan)
        before anything is written, so an invalid window raises up-front without
        leaving a partially-written set of epoch files.

        A site left with no windows has any previously saved files removed, so clearing
        its rows and saving drops it from the results.
        """
        site_to_frame = validated_epoch_frames(site_traces=self.site_traces, site_to_epochs=self._site_to_epochs())
        write_tonic_results(
            filepath=self.filepath, site_traces=self.site_traces, sites=self.sites, site_to_frame=site_to_frame
        )
        record_step_completion(folders=[self.filepath], step="tonic_analysis")

    def save_to_all_runs(self) -> list[str]:
        """Save this run, then write each site's windows to the same-named site in every other run.

        Each other run's recording sites that this run also has take this run's windows,
        including an empty set, which removes that site's saved results. Its sites this
        run lacks are left as they are. Every run's windows are validated against that
        run's own timespans before anything is written.

        Returns
        -------
        list of str
            The other run folders that share no recording site with this run, and so
            were left unchanged.

        Raises
        ------
        ValueError
            If a window does not fit a recording in any of the runs.
        """
        site_to_epochs = self._site_to_epochs()
        run_plans = [(self.filepath, self.site_traces, self.sites)]
        unmatched_runs = []
        for folder in self.other_run_folders:
            traces = load_site_traces(folder)
            shared_sites = [site for site in traces if site in site_to_epochs]
            if not shared_sites:
                unmatched_runs.append(folder)
                continue
            run_plans.append((folder, traces, shared_sites))

        run_to_frames = {}
        for folder, traces, sites in run_plans:
            try:
                run_to_frames[folder] = validated_epoch_frames(
                    site_traces=traces, site_to_epochs={site: site_to_epochs[site] for site in sites}
                )
            except ValueError as error:
                raise ValueError(f"In run {folder}: {error}") from error

        for folder, traces, sites in run_plans:
            write_tonic_results(filepath=folder, site_traces=traces, sites=sites, site_to_frame=run_to_frames[folder])
        record_step_completion(folders=[folder for folder, _, _ in run_plans], step="tonic_analysis")
        return unmatched_runs

    def _remove_row(self, row: TonicEpochRow) -> None:
        self.site_to_rows[self.site_select.value].remove(row)
        self._render_rows()
        self.refresh_spans()

    def _on_site_change(self, event: object) -> None:
        self._render_rows()
        # A new site means new traces, so the layout is rebuilt; give it a fresh pipe
        # so the discarded plot stops receiving updates.
        self.spans_pipe = make_spans_pipe(windows=self.colored_windows_for(self.site_select.value))
        self.plot_pane.object = self._make_plot()

    def _make_plot(self) -> object:
        site = self.site_select.value
        trace = self.site_traces[site]
        return build_stacked_traces(
            x=trace["x"],
            traces={"Z-Score": trace["y_zscore"], "ΔF/F": trace["y_dff"]},
            spans=self.spans_pipe,
        )

    def _on_save(self, event: object) -> None:
        try:
            self.save()
        except ValueError as error:
            logger.error(str(error))
            if pn.state.notifications is not None:
                pn.state.notifications.error(str(error), duration=0)
            return
        if self.on_saved is not None:
            self.on_saved()
        if pn.state.notifications is not None:
            pn.state.notifications.success("Tonic epoch windows saved.", duration=4000)

    def _show_unmatched_runs(self, unmatched_runs: list[str]) -> None:
        self.unmatched_runs_panel.visible = bool(unmatched_runs)
        if not unmatched_runs:
            self.unmatched_runs_panel.object = ""
            return
        labels = relative_output_labels([self.filepath] + self.other_run_folders)
        self.unmatched_runs_panel.object = _unmatched_runs_html(
            unmatched_runs=[labels[run] for run in unmatched_runs], sites=self.sites
        )
        logger.warning(
            "%s runs share no recording site with %s and were left unchanged: %s",
            len(unmatched_runs),
            self.filepath,
            ", ".join(unmatched_runs),
        )

    def _on_save_to_all_runs(self, event: object) -> None:
        try:
            unmatched_runs = self.save_to_all_runs()
        except ValueError as error:
            logger.error(str(error))
            if pn.state.notifications is not None:
                pn.state.notifications.error(str(error), duration=0)
            return
        if self.on_saved is not None:
            self.on_saved()
        self._show_unmatched_runs(unmatched_runs)
        saved_count = 1 + len(self.other_run_folders) - len(unmatched_runs)
        if pn.state.notifications is None:
            return
        if unmatched_runs:
            pn.state.notifications.warning(
                f"Tonic epoch windows saved to {saved_count} runs. "
                f"{len(unmatched_runs)} runs were left unchanged; they are listed below Save.",
                duration=8000,
            )
        else:
            pn.state.notifications.success(f"Tonic epoch windows saved to {saved_count} runs.", duration=4000)


def _unmatched_runs_html(*, unmatched_runs: list[str], sites: list[str]) -> str:
    """A boxed note naming the runs Save to All Runs left unchanged, their labels in scrolling columns."""
    site_chips = "".join(
        f"<code style='font-family: {MONOSPACE_FAMILY}; font-size: {MONOSPACE_SCALE}; background: #F1F3F5; "
        f"border-radius: 4px; padding: 1px 6px; margin-left: 4px;'>{html.escape(site)}</code>"
        for site in sites
    )
    run_items = "".join(
        f"<li style='break-inside: avoid; padding: 2px 0; overflow: hidden; text-overflow: ellipsis; "
        f"white-space: nowrap;' title='{html.escape(run)}'>{html.escape(run)}</li>"
        for run in unmatched_runs
    )
    return f"""
<div style="background: white; border: 1px solid #C8CCD0; border-left: 4px solid {AMBER};
            border-radius: 6px; padding: 12px 16px; color: {INK}; font-size: {BODY_SIZE};">
  <div style="font-size: {HEADING_SIZE}; font-weight: {SEMIBOLD}; margin-bottom: 4px;">
    {len(unmatched_runs)} runs left unchanged
  </div>
  <div style="color: {SECONDARY_INK}; margin-bottom: 10px;">
    Recording sites are matched by name, and these runs record none of this run's sites:{site_chips}
  </div>
  <ul style="list-style: none; margin: 0; padding: 8px 10px; max-height: 168px; overflow-y: auto;
             columns: 220px; column-gap: 24px; background: #F8F9FA; border-radius: 4px;
             font-family: {MONOSPACE_FAMILY}; font-size: {SMALL_SIZE};">
    {run_items}
  </ul>
</div>
"""


def build_tonic_epoch_page(
    *, run_folders: list[str], on_saved: Callable[[], None] | None = None
) -> pn.viewable.Viewable:
    """Compose the Tonic Analysis page across all run folders.

    Parameters
    ----------
    run_folders : list of str
        Session output (run) directories to offer for epoch definition.
    on_saved : callable, optional
        Called with no arguments after a run folder's epochs are saved.

    Returns
    -------
    pn.viewable.Viewable
        A single page; when there is more than one run folder a selector switches
        between them so only the selected folder's traces are rendered at a time.
    """
    return build_run_folder_page(
        run_folders=run_folders,
        build_folder_page=lambda filepath, run_field: TonicEpochConfig(
            filepath, load_site_traces(filepath), run_folders=run_folders, run_field=run_field, on_saved=on_saved
        ).widget,
    )


def _tonic_result_sites(filepath: str) -> list[str]:
    sites = []
    for path in sorted(Path(filepath).glob("tonic_*.h5")):
        basename = path.name
        sites.append(basename[len("tonic_") : -len(".h5")])
    return sites


class TonicResultsView:
    """Read-only view of tonic results for a single run folder.

    For each recording site it charts each epoch's change from a selectable
    baseline epoch — the headline result — above the preprocessed traces with the
    analysed windows shaded, and a table carrying both the absolute means and the
    same differences. Because the choice of baseline is a viewing decision, moving
    the selector re-bases the bars and the ``diff_zscore`` / ``diff_dff`` columns.
    """

    def __init__(self, filepath: str, *, run_fields: list[pn.viewable.Viewable] = ()) -> None:
        self.filepath = filepath
        self.sites = _tonic_result_sites(filepath)

        self.site_select = pn.widgets.Select(options=self.sites, value=self.sites[0], width=220, margin=CONTROL_MARGIN)
        means = self._means(self.sites[0])
        self.baseline_select = pn.widgets.Select(
            options=list(means.index), value=list(means.index)[0], width=220, margin=CONTROL_MARGIN
        )
        self.bars_pane = pn.pane.HoloViews(self._make_bars(), sizing_mode="stretch_width")
        self.plot_pane = pn.pane.HoloViews(self._make_plot(), sizing_mode="stretch_width")
        self.table_pane = pn.pane.DataFrame(self._means_with_diff(), width=520)

        self.site_select.param.watch(self._on_site_change, "value")
        self.baseline_select.param.watch(self._refresh, "value")

        self.widget = plot_page(
            note="Each epoch's mean signal, measured against the baseline epoch.",
            fields=[
                *run_fields,
                toolbar_field("Recording Site", self.site_select),
                toolbar_field("Baseline Epoch", self.baseline_select),
            ],
            body=[self.bars_pane, pn.pane.Markdown(_BASELINE_HINT), self.plot_pane, self.table_pane],
        )

    def _means(self, site: str) -> pd.DataFrame:
        return pd.read_hdf(Path(self.filepath) / ("tonic_" + site + ".h5"), key="df")

    def _make_bars(self) -> hv.Layout:
        """Each epoch's change from the baseline epoch, as bars, one panel per signal.

        The change is what the experiment asks about, so it is what the bars encode; the
        absolute means the differences are taken from stay in the table. The baseline
        epoch is included at zero rather than dropped, so it stays visible as the
        reference the others are measured against. z-score and dF/F differ by orders of
        magnitude, so they get a panel each rather than a shared axis that would flatten
        one of them.
        """
        table = self._means_with_diff()
        baseline = self.baseline_select.value
        epochs = list(table.index)
        colors = [epoch_color(index) for index in range(len(epochs))]

        panels = []
        for column, label in (("diff_zscore", "Δ Mean Z-Score"), ("diff_dff", "Δ Mean ΔF/F")):
            values = [float(table.loc[epoch, column]) for epoch in epochs]
            bars = hv.Bars(list(zip(epochs, values, strict=True)), "Epoch", label).opts(
                color=hv.dim("Epoch").categorize(dict(zip(epochs, colors, strict=True))),
                title=f"{label} vs. {baseline}",
                responsive=True,
                height=280,
                xrotation=30,
                tools=["hover"],
            )
            # Bars run either side of zero, so mark no-change explicitly rather than
            # leaving it to be inferred from where the negative bars turn over.
            no_change = hv.HLine(0.0).opts(color=_ZERO_LINE_COLOR, line_dash="dashed", line_width=1.5)
            panels.append(bars * no_change)
        return hv.Layout(panels).cols(2)

    def _means_with_diff(self) -> pd.DataFrame:
        means = self._means(self.site_select.value)
        baseline = self.baseline_select.value
        diff = means - means.loc[baseline]
        return pd.DataFrame(
            {
                "mean_zscore": means["mean_zscore"],
                "mean_dff": means["mean_dff"],
                "diff_zscore": diff["mean_zscore"],
                "diff_dff": diff["mean_dff"],
            }
        )

    def _make_plot(self) -> object:
        site = self.site_select.value
        timestamps = np.asarray(read_hdf5("timeCorrection_" + site, self.filepath, "timestampNew")).ravel()
        traces = {
            "Z-Score": np.asarray(read_hdf5("", Path(self.filepath) / ("z_score_" + site + ".hdf5"), "data")).ravel(),
            "ΔF/F": np.asarray(read_hdf5("", Path(self.filepath) / ("dff_" + site + ".hdf5"), "data")).ravel(),
        }
        # The analysed windows are fixed on disk, so the pipe is seeded once per rebuild
        # rather than driven by edits; it is retained so the spans layer keeps its source.
        epochs = read_tonic_epochs(self.filepath, site)
        self.spans_pipe = make_spans_pipe(
            windows=[
                (float(row["start"]), float(row["end"]), epoch_color(index))
                for index, (_, row) in enumerate(epochs.iterrows())
            ]
        )
        return build_stacked_traces(
            x=timestamps,
            traces=traces,
            spans=self.spans_pipe,
        )

    def _on_site_change(self, event: object) -> None:
        means = self._means(self.site_select.value)
        self.baseline_select.options = list(means.index)
        self.baseline_select.value = list(means.index)[0]
        self._refresh(event)

    def _refresh(self, event: object) -> None:
        self.bars_pane.object = self._make_bars()
        self.plot_pane.object = self._make_plot()
        self.table_pane.object = self._means_with_diff()


def build_tonic_results_view(filepath: str, *, run_fields: list[pn.viewable.Viewable] = ()) -> pn.Column:
    """Build the Step-5 tonic results panel for a run folder.

    Returns a short note when the folder holds no ``tonic_<site>.h5`` results so
    the tab can be shown unconditionally.

    Parameters
    ----------
    filepath : str
        Output directory: a session run folder or a group folder.
    run_fields : list of pn.viewable.Viewable, optional
        Toolbar fields placed first, such as the page's Output Folder dropdown.
    """
    if not _tonic_result_sites(filepath):
        message = pn.pane.Markdown("_No tonic/basal analysis results in this session._")
        return plot_page(fields=list(run_fields), body=[message]) if run_fields else pn.Column(message)
    return TonicResultsView(filepath, run_fields=run_fields).widget
