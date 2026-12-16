"""The PSTH Comparisons tab: every PSTH comparison Step 4 and Group Analysis computed.

Three cards share one metric. The first shows an event tested against baseline and the second two events
compared, both within one output folder, from the folder's ``psth_significance_output``. The third shows
one event compared between two groups, from the comparison folders Group Analysis writes. Each card shows
its unit of analysis, locked to the one the results were computed at: a session run's trials, or a group's
unit chosen on the Home tab. Its facts say what is compared, how many units entered and whether the
comparison is paired, and a plot draws each unit's trace.
"""

import json
from itertools import permutations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import panel as pn

from .parameterized_plotter import METRIC_LABELS, PSTH_METRICS
from .plot_card import CONTROL_MARGIN, plot_card, run_folder_width, toolbar_field
from .typography import BODY_SIZE, INK, SECONDARY_INK, SEMIBOLD, SMALL_SIZE, title_case
from ..analysis.io_utils import (
    PSTH_SIGNIFICANCE_DIRNAME,
    PSTH_SIGNIFICANCE_PREFIX,
    recording_sites_for_output_directory,
)
from ..analysis.standard_io import read_psth_significance_from_hdf5
from ..orchestration.psth_significance import comparison_name, psth_sample_columns
from ..utils.group_comparisons import read_comparison_manifest
from ..utils.session_table import SESSION_UNIT
from ..utils.utils import (
    GROUP_MEMBERS_FILENAME,
    is_group_folder,
    parse_group_name,
    read_Df,
)
from ..visualization.group_comparison import build_group_overlay, build_unit_traces
from ..visualization.psth_significance import build_significance_panel

if TYPE_CHECKING:
    from .visualization_page import OutputFolder

TRIAL_UNIT = "Trial"

_FACT_LABEL_STYLE = f"font-size: {SMALL_SIZE}; font-weight: {SEMIBOLD}; color: {SECONDARY_INK}; white-space: nowrap;"
_FACT_VALUE_STYLE = f"font-size: {BODY_SIZE}; color: {INK}; margin-top: 2px;"

UNIT_OF_ANALYSIS_HELP = (
    "What counts as one independent sample. A session run's samples are its trials. A group's are set by the "
    "Unit of Analysis in the Home tab's Significance Testing section, where its sessions are averaged into one "
    "trace per unit, such as per subject."
)


def folder_unit(path: str) -> str:
    """Return the unit of analysis an output folder's results were computed at.

    Parameters
    ----------
    path : str
        A session run folder or a group folder.

    Returns
    -------
    str
        ``"Trial"`` for a run folder; for a group, the unit of analysis it was averaged into: ``"Session"`` or a
        session-table column such as the subject.
    """
    if not is_group_folder(path):
        return TRIAL_UNIT
    with (Path(path) / GROUP_MEMBERS_FILENAME).open() as file:
        manifest = json.load(file)
    # Group Analysis kept one column per member session before it recorded a unit of analysis.
    return manifest.get("unit_of_analysis", SESSION_UNIT)


def folder_comparisons(*, path: str, events: list[str], metrics: list[str]) -> dict[tuple, str]:
    """Find the significance results Step 4 or Group Analysis wrote into an output folder.

    Parameters
    ----------
    path : str
        The output folder.
    events : list of str
        Its event labels, without the recording site.
    metrics : list of str
        The metrics it holds PSTH results for.

    Returns
    -------
    dict
        For each result, ``(metric, event_a, event_b)``, where the events carry their recording site and
        ``event_b`` is None for a test against baseline, mapped to the result's name.
    """
    results_folder = Path(path) / PSTH_SIGNIFICANCE_DIRNAME
    if not results_folder.is_dir():
        return {}
    pairs = [(event, None) for event in events] + list(permutations(events, 2))
    found = {}
    for metric in metrics:
        for site in recording_sites_for_output_directory(path):
            for event_a, event_b in pairs:
                name = comparison_name(
                    event_a=event_a, event_b=event_b, recording_site=site, basename=f"{metric}_{site}"
                )
                if (results_folder / f"{PSTH_SIGNIFICANCE_PREFIX}{name}.h5").exists():
                    found[(metric, f"{event_a}_{site}", None if event_b is None else f"{event_b}_{site}")] = name
    return found


def event_recording_site(*, folder: str, event: str) -> str:
    """Return the recording site an event label names, among those an output folder holds.

    Parameters
    ----------
    folder : str
        A session run folder or a group folder.
    event : str
        The event label, carrying its recording site, such as ``reward_left_dms``.

    Returns
    -------
    str
        The longest of the folder's recording sites the label ends with, so a site such as ``left_dms`` is kept
        whole.
    """
    sites = [site for site in recording_sites_for_output_directory(folder) if event.endswith(f"_{site}")]
    return max(sites, key=len)


def group_comparison_results(comparison_folder: str) -> dict[tuple[str, str], str]:
    """Find the results a group comparison folder holds.

    Parameters
    ----------
    comparison_folder : str
        A group comparison folder, ``groups/<column>/<a>_vs_<b>_comparison``.

    Returns
    -------
    dict
        ``(metric, event)``, the event carrying its recording site, mapped to the result's name.
    """
    sites = recording_sites_for_output_directory(
        read_comparison_manifest(comparison_folder=comparison_folder)["group_a"]
    )
    found = {}
    for path in sorted(Path(comparison_folder).glob(f"{PSTH_SIGNIFICANCE_PREFIX}*.h5")):
        name = path.name[len(PSTH_SIGNIFICANCE_PREFIX) : -len(".h5")]
        for metric in PSTH_METRICS:
            for site in sites:
                suffix = f"_{metric}_{site}"
                if name.endswith(suffix):
                    found[(metric, name[: -len(suffix)])] = name
    return found


def unit_traces(*, folder: str, event: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the trace of each unit an output folder's PSTH of one event holds.

    Parameters
    ----------
    folder : str
        A session run folder, whose units are trials, or a group folder.
    event : str
        The event label, carrying its recording site.
    metric : str
        The PSTH metric, such as ``z_score``.

    Returns
    -------
    tuple of np.ndarray
        ``(timestamps, traces)``, ``traces`` of shape ``(num_units, num_timepoints)``.
    """
    site = event_recording_site(folder=folder, event=event)
    psth = read_Df(folder, event, f"{metric}_{site}")
    traces = np.asarray(psth[psth_sample_columns(psth)], dtype=float).T
    return np.asarray(psth["timestamps"], dtype=float), traces


def comparison_facts(*, comparison: str, n: str, design: str | None) -> str:
    """Lay out what a comparison compares, how many units entered and its design, side by side.

    Parameters
    ----------
    comparison : str
        What is compared, such as ``drug − saline``.
    n : str
        How many units entered, such as ``10`` or ``50 and 40``.
    design : str or None
        How the two sides were compared, such as ``"Paired"``, or None for a single side.

    Returns
    -------
    str
        HTML: one labeled value per fact.
    """
    facts = [("Comparison", comparison), ("n", n)]
    if design is not None:
        facts.append(("Design", design))
    cells = "".join(
        f"<div><div style='{_FACT_LABEL_STYLE}'>{label}</div><div style='{_FACT_VALUE_STYLE}'>{value}</div></div>"
        for label, value in facts
    )
    return f"<div style='display: flex; gap: 32px; flex-wrap: wrap;'>{cells}</div>"


class PsthComparisonsView:
    """The PSTH Comparisons tab over the computed comparisons.

    Parameters
    ----------
    output_folders : list of OutputFolder
        The selected session runs and groups. Those holding significance results feed the first two cards.
    comparison_folders : list of str
        The group comparison folders Group Analysis wrote, which feed the third card.
    """

    def __init__(self, *, output_folders: list["OutputFolder"], comparison_folders: list[str]) -> None:
        self.folders: dict[str, tuple[str, dict[tuple, str]]] = {}
        for output_folder in output_folders:
            results = folder_comparisons(
                path=output_folder.path, events=output_folder.events, metrics=output_folder.available_metrics
            )
            if results:
                self.folders[output_folder.path] = (output_folder.label, results)
        self.group_comparisons = {}
        for comparison_folder in comparison_folders:
            results = group_comparison_results(comparison_folder)
            if results:
                self.group_comparisons[comparison_folder] = results
        self.metric_select = pn.widgets.Select(width=140, margin=CONTROL_MARGIN)
        if self.is_empty:
            return

        found = {key[0] for _, results in self.folders.values() for key in results}
        found |= {key[0] for results in self.group_comparisons.values() for key in results}
        metrics = [metric for metric in PSTH_METRICS if metric in found]
        self.metric_select.options = {METRIC_LABELS[metric]: metric for metric in metrics}
        self.metric_select.value = metrics[0]
        self.baseline_card = _BaselineCard(view=self)
        self.events_card = _EventsCard(view=self)
        self.groups_card = _GroupsCard(view=self)
        self.metric_select.param.watch(lambda event: self._on_metric_change(), "value")

    @property
    def is_empty(self) -> bool:
        """Whether no comparison was computed, so there is nothing to show."""
        return not self.folders and not self.group_comparisons

    @property
    def metric(self) -> str:
        """The metric every card shows."""
        return self.metric_select.value

    def _on_metric_change(self) -> None:
        for card in (self.baseline_card, self.events_card, self.groups_card):
            if card.card.visible:
                card.update()

    @property
    def widget(self) -> pn.Column:
        """The Display Settings card, then one card per kind of comparison."""
        return pn.Column(
            plot_card(
                title="Display Settings",
                note="These apply to every plot on this tab.",
                fields=[toolbar_field("Metric", self.metric_select)],
            ),
            self.baseline_card.card,
            self.events_card.card,
            self.groups_card.card,
            sizing_mode="stretch_width",
        )


class _Card:
    """The parts every comparison card has: a caption, its plots, and a locked unit of analysis."""

    title = ""

    def __init__(self, *, view: PsthComparisonsView) -> None:
        self.view = view
        # The left margin lines the facts up with the toolbar's labels above them.
        self.caption = pn.pane.HTML(sizing_mode="stretch_width", margin=(8, 10, 4, 23))
        # Unlinked: Panel otherwise gives every plot on the page with the same axis labels one shared
        # range, stretched to cover all of them.
        self.upper_pane = pn.pane.HoloViews(sizing_mode="stretch_width", linked_axes=False)
        self.traces_pane = pn.pane.HoloViews(sizing_mode="stretch_width", linked_axes=False)
        self.lower_pane = pn.pane.HoloViews(sizing_mode="stretch_width", linked_axes=False)
        self.unit_select = pn.widgets.Select(width=160, margin=CONTROL_MARGIN, disabled=True)
        self._updating = False

    def _set_options(self, select: pn.widgets.Select, options: list[str]) -> None:
        value = select.value if select.value in options else (options[0] if options else None)
        select.options = options
        select.value = value

    def _show_unit(self, unit: str) -> None:
        self.unit_select.options = [unit]
        self.unit_select.value = unit

    def update(self) -> None:
        if self._updating:
            return
        # Choosing a folder, group or event changes what the controls after it can offer.
        self._updating = True
        self._refresh_choices()
        self._updating = False
        self._render()

    def _show_message(self, message: str) -> None:
        self.caption.object = message
        self.upper_pane.visible = False
        self.traces_pane.visible = False
        self.lower_pane.visible = False

    def _show_traces(self, *, folders: dict[str, tuple[str, str]], unit: str, result: pd.DataFrame) -> None:
        """Draw each unit's trace of every side, from its ``(folder, event)``, keyed by the side's name."""
        traces = {}
        for name, (folder, event) in folders.items():
            timestamps, traces[name] = unit_traces(folder=folder, event=event, metric=self.view.metric)
        self.traces_pane.object = build_unit_traces(
            timestamps=timestamps,
            traces=traces,
            value_label=METRIC_LABELS[self.view.metric],
            title=f"One Trace per {title_case(unit)}",
            significant=result["significant"].to_numpy(),
            significance_level=float(result["alpha"].iloc[0]),
        )
        self.traces_pane.visible = True

    def _show_difference(
        self,
        *,
        result: pd.DataFrame,
        means: dict[str, np.ndarray],
        errors: dict[str, np.ndarray],
        name_a: str,
        name_b: str,
    ) -> None:
        # Step 4 recorded no design before it learned to pair, when every pair was computed unpaired.
        paired = "paired" in result and bool(result["paired"].iloc[0])
        n_a, n_b = int(result["n"].iloc[0]), int(result["n_b"].iloc[0])
        tested = bool(np.isfinite(result["ci_lower"].to_numpy()).any())
        design = "Paired" if paired else "Unpaired"
        self.caption.object = comparison_facts(
            comparison=f"{name_a} − {name_b}",
            n=f"{n_a} in both" if paired else f"{n_a} and {n_b}",
            design=design if tested else f"{design}, not tested",
        )
        metric = METRIC_LABELS[self.view.metric]
        timestamps = result["timestamps"].to_numpy()
        significance_level = float(result["alpha"].iloc[0])
        self.upper_pane.object = build_group_overlay(
            timestamps=timestamps,
            means=means,
            errors=errors,
            value_label=metric,
            title="Mean ± Standard Error",
            significant=result["significant"].to_numpy(),
            significance_level=significance_level,
        )
        self.lower_pane.object = build_significance_panel(
            timestamps=timestamps,
            estimate=result["estimate"].to_numpy(),
            ci_lower=result["ci_lower"].to_numpy(),
            ci_upper=result["ci_upper"].to_numpy(),
            significant=result["significant"].to_numpy(),
            value_label=f"Difference in {metric}",
            estimate_label=f"{name_a} − {name_b}",
            significance_level=significance_level,
            title=f"Difference: {name_a} − {name_b}",
        )
        self.upper_pane.visible = True
        self.lower_pane.visible = tested

    def fields(self) -> list[pn.viewable.Viewable]:
        raise NotImplementedError

    def _controls(self) -> list[pn.widgets.Widget]:
        raise NotImplementedError

    def _refresh_choices(self) -> None:
        raise NotImplementedError

    def _render(self) -> None:
        raise NotImplementedError

    def _build_card(self, *, visible: bool) -> None:
        self.card = plot_card(
            title=self.title,
            note="",
            fields=[
                *self.fields(),
                toolbar_field(
                    "Unit of Analysis",
                    self.unit_select,
                    pn.widgets.TooltipIcon(value=UNIT_OF_ANALYSIS_HELP, margin=(5, 0, 0, 0)),
                ),
            ],
            body=[self.caption, self.upper_pane, self.traces_pane, self.lower_pane],
        )
        self.card.visible = visible
        if visible:
            self.update()
            for widget in self._controls():
                widget.param.watch(lambda event: self.update(), "value")


class _FolderCard(_Card):
    """A card over the significance results inside one output folder at a time."""

    def __init__(self, *, view: PsthComparisonsView, between_events: bool) -> None:
        super().__init__(view=view)
        self.between_events = between_events
        labels = {
            label: path
            for path, (label, results) in view.folders.items()
            if any((key[2] is not None) == between_events for key in results)
        }
        self.folder_select = pn.widgets.Select(
            options=labels,
            width=run_folder_width(labels=list(labels)) if labels else 160,
            margin=CONTROL_MARGIN,
        )

    @property
    def folder(self) -> str:
        return self.folder_select.value

    def _results(self) -> dict[tuple, str]:
        """The chosen folder's results of this card's kind for the chosen metric."""
        _, results = self.view.folders[self.folder]
        return {
            key: name
            for key, name in results.items()
            if key[0] == self.view.metric and (key[2] is not None) == self.between_events
        }

    def _read(self, name: str) -> pd.DataFrame:
        return read_psth_significance_from_hdf5(filepath=Path(self.folder) / PSTH_SIGNIFICANCE_DIRNAME, name=name)


class _BaselineCard(_FolderCard):
    title = "Event vs Baseline"

    def __init__(self, *, view: PsthComparisonsView) -> None:
        super().__init__(view=view, between_events=False)
        self.event_select = pn.widgets.Select(width=260, margin=CONTROL_MARGIN)
        self._build_card(visible=bool(self.folder_select.options))

    def fields(self) -> list[pn.viewable.Viewable]:
        return [toolbar_field("Output Folder", self.folder_select), toolbar_field("Event", self.event_select)]

    def _controls(self) -> list[pn.widgets.Widget]:
        return [self.folder_select, self.event_select]

    def _refresh_choices(self) -> None:
        self._set_options(self.event_select, [key[1] for key in self._results()])
        self._show_unit(folder_unit(self.folder))

    def _render(self) -> None:
        event = self.event_select.value
        if event is None:
            self._show_message("<i>This folder holds no test against baseline for this metric.</i>")
            return
        result = self._read(self._results()[(self.view.metric, event, None)])
        self.caption.object = comparison_facts(
            comparison=f"{event} vs zero", n=str(int(result["n"].iloc[0])), design=None
        )
        self.upper_pane.object = build_significance_panel(
            timestamps=result["timestamps"].to_numpy(),
            estimate=result["estimate"].to_numpy(),
            ci_lower=result["ci_lower"].to_numpy(),
            ci_upper=result["ci_upper"].to_numpy(),
            significant=result["significant"].to_numpy(),
            value_label=METRIC_LABELS[self.view.metric],
            estimate_label="Mean",
            significance_level=float(result["alpha"].iloc[0]),
            title=event,
        )
        self.upper_pane.visible = True
        self._show_traces(folders={event: (self.folder, event)}, unit=folder_unit(self.folder), result=result)
        self.lower_pane.visible = False


class _EventsCard(_FolderCard):
    title = "Event A vs Event B"

    def __init__(self, *, view: PsthComparisonsView) -> None:
        super().__init__(view=view, between_events=True)
        self.event_a_select = pn.widgets.Select(width=260, margin=CONTROL_MARGIN)
        self.event_b_select = pn.widgets.Select(width=260, margin=CONTROL_MARGIN)
        self._build_card(visible=bool(self.folder_select.options))

    def fields(self) -> list[pn.viewable.Viewable]:
        return [
            toolbar_field("Output Folder", self.folder_select),
            toolbar_field("Event A", self.event_a_select),
            toolbar_field("Event B", self.event_b_select),
        ]

    def _controls(self) -> list[pn.widgets.Widget]:
        return [self.folder_select, self.event_a_select, self.event_b_select]

    def _refresh_choices(self) -> None:
        results = self._results()
        self._set_options(self.event_a_select, list(dict.fromkeys(key[1] for key in results)))
        self._set_options(self.event_b_select, [key[2] for key in results if key[1] == self.event_a_select.value])
        self._show_unit(folder_unit(self.folder))

    def _render(self) -> None:
        event_a, event_b = self.event_a_select.value, self.event_b_select.value
        if event_a is None:
            self._show_message("<i>This folder holds no comparison between events for this metric.</i>")
            return
        result = self._read(self._results()[(self.view.metric, event_a, event_b)])
        site = event_recording_site(folder=self.folder, event=event_a)
        psths = {event: read_Df(self.folder, event, f"{self.view.metric}_{site}") for event in (event_a, event_b)}
        self._show_difference(
            result=result,
            means={event: psth["mean"].to_numpy() for event, psth in psths.items()},
            errors={event: psth["err"].to_numpy() for event, psth in psths.items()},
            name_a=event_a,
            name_b=event_b,
        )
        self._show_traces(
            folders={event: (self.folder, event) for event in (event_a, event_b)},
            unit=folder_unit(self.folder),
            result=result,
        )


class _GroupsCard(_Card):
    title = "Group A vs Group B"

    def __init__(self, *, view: PsthComparisonsView) -> None:
        super().__init__(view=view)
        # Each comparison folder as (group-by column, group A's name, group B's name, group A's folder).
        self.comparisons = {}
        for folder in view.group_comparisons:
            manifest = read_comparison_manifest(comparison_folder=folder)
            self.comparisons[folder] = (
                Path(folder).parent.name,
                parse_group_name(manifest["group_a"]),
                parse_group_name(manifest["group_b"]),
                manifest["group_a"],
            )
        self.column_select = pn.widgets.Select(width=180, margin=CONTROL_MARGIN)
        self.group_a_select = pn.widgets.Select(width=180, margin=CONTROL_MARGIN)
        self.group_b_select = pn.widgets.Select(width=180, margin=CONTROL_MARGIN)
        self.event_select = pn.widgets.Select(width=260, margin=CONTROL_MARGIN)
        self._build_card(visible=bool(self.comparisons))

    def fields(self) -> list[pn.viewable.Viewable]:
        return [
            toolbar_field("Group By", self.column_select),
            toolbar_field("Group A", self.group_a_select),
            toolbar_field("Group B", self.group_b_select),
            toolbar_field("Event", self.event_select),
        ]

    def _controls(self) -> list[pn.widgets.Widget]:
        return [self.column_select, self.group_a_select, self.group_b_select, self.event_select]

    def _folder(self) -> str:
        chosen = (self.column_select.value, self.group_a_select.value, self.group_b_select.value)
        (folder,) = [folder for folder, described in self.comparisons.items() if described[:3] == chosen]
        return folder

    def _refresh_choices(self) -> None:
        described = list(self.comparisons.values())
        self._set_options(self.column_select, list(dict.fromkeys(column for column, *_ in described)))
        in_column = [entry for entry in described if entry[0] == self.column_select.value]
        self._set_options(self.group_a_select, list(dict.fromkeys(entry[1] for entry in in_column)))
        self._set_options(
            self.group_b_select, [entry[2] for entry in in_column if entry[1] == self.group_a_select.value]
        )
        folder = self._folder()
        results = self.view.group_comparisons[folder]
        self._set_options(self.event_select, [event for metric, event in results if metric == self.view.metric])
        self._show_unit(folder_unit(self.comparisons[folder][3]))

    def _render(self) -> None:
        folder = self._folder()
        event = self.event_select.value
        if event is None:
            self._show_message("<i>This comparison holds no result for this metric.</i>")
            return
        result = read_psth_significance_from_hdf5(
            filepath=folder, name=self.view.group_comparisons[folder][(self.view.metric, event)]
        )
        name_a, name_b = self.group_a_select.value, self.group_b_select.value
        self._show_difference(
            result=result,
            means={name_a: result["mean_a"].to_numpy(), name_b: result["mean_b"].to_numpy()},
            errors={name_a: result["err_a"].to_numpy(), name_b: result["err_b"].to_numpy()},
            name_a=name_a,
            name_b=name_b,
        )
        manifest = read_comparison_manifest(comparison_folder=folder)
        self._show_traces(
            folders={name_a: (manifest["group_a"], event), name_b: (manifest["group_b"], event)},
            unit=folder_unit(manifest["group_a"]),
            result=result,
        )
