"""The Across Runs tab: one event's mean PSTH from every chosen output folder, overlaid or side by side."""

import math
from dataclasses import dataclass
from pathlib import Path

import holoviews as hv
import pandas as pd
import panel as pn
import param

from .header import LOGO_BLUE
from .parameterized_plotter import METRIC_LABELS, PSTH_METRICS
from .plot_card import CONTROL_MARGIN, plot_page, plot_with_side_panel, toolbar_field
from .tile_toggle import GRID_ICON, OVERLAY_ICON, Tile, tile_toggle_stylesheet
from ..analysis.io_utils import recording_sites_for_output_directory
from ..visualization.labels import TIME_LABEL

OVERLAY = "Overlay"
SIDE_BY_SIDE = "Side by Side"
LAYOUTS = [OVERLAY, SIDE_BY_SIDE]
PALETTES = ["GuPPy", "Category10", "Category20", "Colorblind", "Dark2", "Set1"]

OVERLAY_HEIGHT = 450
# Side by Side draws a fixed-size panel per output folder, this many to a row.
PANEL_COLUMNS = 3
PANEL_WIDTH = 360
PANEL_HEIGHT = 260

# A trace is drawn with at most this many points, so a hundred folders' means stay quick to draw.
MAXIMUM_TRACE_POINTS = 2000


@dataclass(frozen=True)
class OutputFolder:
    """One output directory on the Visualization page.

    Parameters
    ----------
    path : str
        The directory: a session run folder or a group folder.
    label : str
        What tells it apart from the other folders on the page.
    events : list of str
        Its event labels (store labels, without the recording site).
    available_metrics : list of str
        The metrics step 4 (or Group Analysis) wrote complete PSTH results for.
    """

    path: str
    label: str
    events: list[str]
    available_metrics: list[str]


def mean_psth_paths(*, output_folders: list[OutputFolder], metric: str) -> dict[str, dict[str, Path]]:
    """Find the PSTH result file of every event at every recording site, in each output folder.

    Parameters
    ----------
    output_folders : list of OutputFolder
        The folders to look in.
    metric : str
        ``"z_score"`` or ``"dff"``.

    Returns
    -------
    dict of str to dict of str to pathlib.Path
        Each ``<event>_<recording site>`` label, in the order first found, mapped from each folder's label to its
        result file. A folder appears under a label only when it holds that file.
    """
    paths: dict[str, dict[str, Path]] = {}
    for output_folder in output_folders:
        if metric not in output_folder.available_metrics:
            continue
        for event in output_folder.events:
            for site in recording_sites_for_output_directory(output_folder.path):
                path = Path(output_folder.path) / f"{event}_{site}_{metric}_{site}.h5"
                if path.exists():
                    paths.setdefault(f"{event}_{site}", {})[output_folder.label] = path
    return paths


def load_mean_trace(*, path: Path) -> pd.DataFrame:
    """Read a PSTH result file's time axis, mean and standard error, thinned for drawing.

    Parameters
    ----------
    path : pathlib.Path
        A ``<event>_<site>_<metric>_<site>.h5`` file.

    Returns
    -------
    pandas.DataFrame
        Columns ``timestamps``, ``mean`` and ``err``, with at most ``MAXIMUM_TRACE_POINTS`` rows.
    """
    frame = pd.read_hdf(path, key="df", mode="r")[["timestamps", "mean", "err"]]
    step = math.ceil(len(frame) / MAXIMUM_TRACE_POINTS)
    return frame.iloc[::step].reset_index(drop=True)


class AcrossRunsView(param.Parameterized):
    """One event's mean PSTH, with its standard error, from each chosen output folder."""

    metric = param.Selector(objects=[])
    event = param.Selector(objects=[])
    folders = param.ListSelector(default=[], objects=[])
    layout = param.Selector(default=OVERLAY, objects=LAYOUTS)
    palette = param.Selector(default="GuPPy", objects=PALETTES)

    def __init__(self, *, output_folders: list[OutputFolder]) -> None:
        metrics = [
            metric
            for metric in PSTH_METRICS
            if any(metric in output_folder.available_metrics for output_folder in output_folders)
        ]
        super().__init__()
        self.output_folders = output_folders
        self._paths: dict[str, dict[str, Path]] = {}
        self._traces: dict[Path, pd.DataFrame] = {}
        self.param.metric.objects = metrics
        self.metric = metrics[0]
        self._on_metric_change()

    @param.depends("metric", watch=True)
    def _on_metric_change(self) -> None:
        self._paths = mean_psth_paths(output_folders=self.output_folders, metric=self.metric)
        events = list(self._paths)
        self.param.event.objects = events
        if self.event in events:
            self._on_event_change()
        else:
            self.event = events[0]

    @param.depends("event", watch=True)
    def _on_event_change(self) -> None:
        # Every folder holding the event is shown at first; a folder chosen before stays chosen while it holds it.
        available = list(self._paths[self.event])
        previous = [label for label in self.folders if label in available]
        self.param.folders.objects = available
        self.folders = previous or available

    def _trace(self, *, label: str) -> pd.DataFrame:
        path = self._paths[self.event][label]
        if path not in self._traces:
            self._traces[path] = load_mean_trace(path=path)
        return self._traces[path]

    def colors(self) -> dict[str, str]:
        """Return each chosen folder's color, in the order chosen, cycling through the palette."""
        base_colors = hv.Cycle(self.palette).values
        return {label: base_colors[i % len(base_colors)] for i, label in enumerate(self.folders)}

    def _mean_with_error(self, *, label: str, color: str) -> hv.Overlay:
        trace = self._trace(label=label)
        curve = hv.Curve((trace["timestamps"], trace["mean"]), kdims=[TIME_LABEL], vdims=["y"], label=label)
        spread = hv.Spread(
            (trace["timestamps"], trace["mean"], trace["err"]), kdims=[TIME_LABEL], vdims=["y", "yerr"], label=label
        )
        return curve.opts(color=color, line_width=1.5) * spread.opts(fill_color=color, fill_alpha=0.25, line_width=0)

    def plot_height(self) -> int:
        """Return the plot's height in pixels: one row of panels per three folders when side by side."""
        if self.layout == OVERLAY:
            return OVERLAY_HEIGHT
        return PANEL_HEIGHT * max(1, math.ceil(len(self.folders) / PANEL_COLUMNS))

    @param.depends("metric", "event", "folders", "layout", "palette")
    def plot(self) -> hv.Element | hv.Overlay | hv.Layout:
        """Draw the chosen folders' mean traces of the chosen event."""
        y_label = METRIC_LABELS[self.metric]
        if not self.folders:
            return hv.Curve([], kdims=[TIME_LABEL], vdims=["y"]).opts(
                responsive=True, height=OVERLAY_HEIGHT, ylabel=y_label
            )
        colors = self.colors()
        if self.layout == OVERLAY:
            overlay = hv.Overlay([self._mean_with_error(label=label, color=colors[label]) for label in self.folders])
            return overlay.opts(
                hv.opts.Curve(responsive=True, height=OVERLAY_HEIGHT, ylabel=y_label, show_legend=True),
                hv.opts.Spread(show_legend=False),
                hv.opts.Overlay(legend_position="right", title=self.event),
            )
        panels = [self._mean_with_error(label=label, color=colors[label]).opts(title=label) for label in self.folders]
        return (
            hv.Layout(panels)
            .cols(PANEL_COLUMNS)
            .opts(
                hv.opts.Curve(width=PANEL_WIDTH, height=PANEL_HEIGHT, ylabel=y_label),
                hv.opts.Overlay(show_legend=False),
            )
        )


LAYOUT_TILES = [Tile(icon=OVERLAY_ICON, accent=LOGO_BLUE), Tile(icon=GRID_ICON, accent=LOGO_BLUE)]


def build_across_runs_view(*, output_folders: list[OutputFolder]) -> pn.Column:
    """Lay out the Across Runs tab: its toolbar, then the plot beside the folders to show.

    Parameters
    ----------
    output_folders : list of OutputFolder
        The folders on the page; those with no PSTH results are left out.

    Returns
    -------
    panel.Column
        The tab's content.
    """
    view = AcrossRunsView(
        output_folders=[output_folder for output_folder in output_folders if output_folder.available_metrics]
    )
    metric_select = pn.widgets.Select.from_param(
        view.param.metric,
        name="",
        width=140,
        margin=CONTROL_MARGIN,
        options={METRIC_LABELS[metric]: metric for metric in view.param.metric.objects},
    )
    layout_toggle = pn.widgets.RadioButtonGroup.from_param(
        view.param.layout,
        name="",
        width=280,
        margin=CONTROL_MARGIN,
        stylesheets=[tile_toggle_stylesheet(tiles=LAYOUT_TILES, compact=True)],
    )
    height = pn.bind(lambda layout, folders: view.plot_height(), view.param.layout, view.param.folders)
    folder_picker = pn.widgets.CrossSelector.from_param(
        view.param.folders, name="", width=300, height=pn.bind(lambda value: value - 30, height), margin=CONTROL_MARGIN
    )
    folder_picker.sizing_mode = "stretch_width"
    return plot_page(
        note="The mean PSTH of one event in each chosen output folder, with its standard error.",
        fields=[
            toolbar_field("Metric", metric_select),
            toolbar_field(
                "Event", pn.widgets.Select.from_param(view.param.event, name="", width=260, margin=CONTROL_MARGIN)
            ),
            toolbar_field("Layout", layout_toggle),
            toolbar_field(
                "Palette", pn.widgets.Select.from_param(view.param.palette, name="", width=130, margin=CONTROL_MARGIN)
            ),
        ],
        body=[
            plot_with_side_panel(
                pn.panel(view.plot, sizing_mode="stretch_width"),
                label="Output Folders",
                picker=folder_picker,
                height=height,
            )
        ],
    )
