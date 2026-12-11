"""The PSTH Comparisons tab: every comparison of PSTHs, each at a chosen unit of analysis.

Three cards share one metric. The first tests an event against baseline, the second compares two
events over the same sessions, and the third compares one event between two groups of sessions that a
session-table column separates. Each card names its unit of analysis, how many units entered, whether
the comparison is paired, and what its lines and bands are. Comparisons are computed when shown, from
the selected runs' trials, and kept for the life of the page.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn

from .parameterized_plotter import METRIC_LABELS, PSTH_METRICS
from .plot_card import CONTROL_MARGIN, plot_card, toolbar_field
from ..analysis.io_utils import recording_sites_for_output_directory
from ..analysis.psth_comparison import compare_sides, compare_to_baseline, side_units
from ..analysis.psth_significance import (
    BOOTSTRAP_SEED,
    MINIMUM_SAMPLES,
    minimum_consecutive_samples_for,
)
from ..orchestration.psth_significance import psth_sample_columns
from ..utils.session_table import RUN_NAME_COLUMN
from ..visualization.group_comparison import build_group_overlay
from ..visualization.psth_significance import build_significance_panel

TRIAL_UNIT = "Trial"
SESSION_UNIT = "Session"

UNIT_OF_ANALYSIS_HELP = (
    "What counts as one independent sample. A session's trials are averaged into one trace per session, and "
    "sessions into one trace per unit, such as per subject. When both sides hold the same units, each unit's "
    "difference is compared (paired)."
)


@dataclass(frozen=True)
class ComparisonRun:
    """One selected session run the comparisons can draw trials from.

    Parameters
    ----------
    path : str
        The run folder.
    session : str
        Its session, as the session table names it.
    attributes : dict of str to str
        Its session's value in each session-table column, and its run name under ``"run name"``.
        An empty value means the session has none.
    events : list of str
        Its event labels.
    available_metrics : list of str
        The metrics it holds PSTH results for.
    """

    path: str
    session: str
    attributes: dict[str, str]
    events: list[str]
    available_metrics: list[str]


@dataclass(frozen=True)
class ComparisonSettings:
    """How the comparisons' confidence intervals are computed.

    Parameters
    ----------
    significance_level : float
        Two-sided alpha.
    num_resamples : int
        Bootstrap resamples per interval.
    filter_window : int
        Preprocessing moving-average window, in samples, which sets the shortest significant stretch kept.
    """

    significance_level: float
    num_resamples: int
    filter_window: int


def unit_options(*, runs: list[ComparisonRun], excluded: str | None = None) -> list[str]:
    """Return the units of analysis the runs can be compared at.

    Parameters
    ----------
    runs : list of ComparisonRun
        The runs a comparison draws from.
    excluded : str, optional
        A column that may not be the unit, such as the one separating the two sides.

    Returns
    -------
    list of str
        ``"Trial"``, then ``"Session"`` when the runs come from more than one session, then every
        session-table column each run has a value in.
    """
    options = [TRIAL_UNIT]
    if len({run.session for run in runs}) > 1:
        options.append(SESSION_UNIT)
        columns = [column for column in runs[0].attributes if column not in (RUN_NAME_COLUMN, excluded)]
        options.extend(column for column in columns if all(run.attributes.get(column) for run in runs))
    return options


def default_unit(options: list[str]) -> str:
    """Return the unit a card starts on: the session when offered, else the trial."""
    return SESSION_UNIT if SESSION_UNIT in options else TRIAL_UNIT


def split_columns(runs: list[ComparisonRun]) -> list[str]:
    """Return the columns that separate the runs into at least two sets.

    Parameters
    ----------
    runs : list of ComparisonRun
        The selected runs.

    Returns
    -------
    list of str
        Session-table columns, and ``"run name"``, holding at least two different values among the runs,
        those with the fewest values first.
    """
    columns = list(runs[0].attributes) if runs else []
    counts = {column: len({run.attributes[column] for run in runs} - {""}) for column in columns}
    return sorted((column for column in columns if counts[column] >= 2), key=lambda column: counts[column])


def unit_noun(unit: str) -> str:
    """Name one unit of analysis in a caption, e.g. ``trial`` or ``subject``."""
    return unit.lower() if unit in (TRIAL_UNIT, SESSION_UNIT) else unit


def describe_baseline(*, event: str, unit: str, n: int, sessions: int, confidence: int) -> str:
    """Build the Event vs Baseline card's caption.

    Parameters
    ----------
    event : str
        The event tested.
    unit : str
        The unit of analysis.
    n : int
        Units entering the test.
    sessions : int
        Sessions the units come from.
    confidence : int
        Confidence level of the interval, in percent.

    Returns
    -------
    str
        Markdown caption.
    """
    return (
        f"**{event}** against baseline (zero). Unit of analysis: {unit_noun(unit)}, n = {n}. "
        f"The line is the mean across {unit_noun(unit)}s and the band its {confidence}% confidence interval; "
        f"the bar along the top marks where the interval excludes zero.{_pooled_warning(unit=unit, sessions=sessions)}"
    )


def describe_difference(
    *, name_a: str, name_b: str, unit: str, paired: bool, n_a: int, n_b: int, sessions: int, confidence: int
) -> str:
    """Build the caption of a card comparing two sides.

    Parameters
    ----------
    name_a, name_b : str
        The two sides, in the order the difference is taken.
    unit : str
        The unit of analysis.
    paired : bool
        Whether the sides share their units.
    n_a, n_b : int
        Units entering from each side.
    sessions : int
        Sessions the units come from.
    confidence : int
        Confidence level of the interval, in percent.

    Returns
    -------
    str
        Markdown caption.
    """
    noun = unit_noun(unit)
    if paired:
        design = f"Paired: the same {n_a} {noun}s are on both sides, and each {noun}'s difference is resampled."
    else:
        design = f"Unpaired: no {noun} is on both sides, so {n_a} and {n_b} {noun}s are resampled independently."
    return (
        f"**{name_a}** minus **{name_b}**. Unit of analysis: {noun}. {design} "
        f"The upper plot shows each side's mean across {noun}s with its standard error. The lower plot shows the "
        f"difference with its {confidence}% confidence interval; the bar along the top marks where the interval "
        f"excludes zero.{_pooled_warning(unit=unit, sessions=sessions)}"
    )


def _pooled_warning(*, unit: str, sessions: int) -> str:
    if unit != TRIAL_UNIT or sessions < 2:
        return ""
    return (
        f" Trials from {sessions} sessions are pooled as independent samples, though trials from the same "
        "session are not independent."
    )


class PsthTrials:
    """The selected runs' PSTH trials, read from disk once each.

    Parameters
    ----------
    runs : list of ComparisonRun
        The selected runs holding PSTH results.
    """

    def __init__(self, runs: list[ComparisonRun]) -> None:
        self.runs = runs
        self._paths: dict[str, dict[str, dict[str, Path]]] = {}
        for metric in PSTH_METRICS:
            paths: dict[str, dict[str, Path]] = {}
            for run in runs:
                if metric not in run.available_metrics:
                    continue
                for event in run.events:
                    for site in recording_sites_for_output_directory(run.path):
                        path = Path(run.path) / f"{event}_{site}_{metric}_{site}.h5"
                        if path.exists():
                            paths.setdefault(f"{event}_{site}", {})[run.path] = path
            if paths:
                self._paths[metric] = paths
        self._trials: dict[Path, pd.DataFrame] = {}
        self._timestamps: dict[Path, np.ndarray] = {}

    @property
    def metrics(self) -> list[str]:
        """The metrics some run holds PSTH results for."""
        return list(self._paths)

    def events(self, metric: str) -> list[str]:
        """The ``<event>_<recording site>`` labels some run holds a PSTH of, in the order first found."""
        return list(self._paths[metric])

    def runs_with(self, *, metric: str, event: str) -> list[ComparisonRun]:
        """The runs holding a PSTH of ``event``."""
        paths = self._paths[metric].get(event, {})
        return [run for run in self.runs if run.path in paths]

    def trials(self, *, metric: str, event: str, run: ComparisonRun) -> pd.DataFrame:
        """One run's trials of an event, one column per trial, one row per timepoint."""
        path = self._paths[metric][event][run.path]
        if path not in self._trials:
            psth = pd.read_hdf(path, key="df", mode="r")
            self._trials[path] = psth[psth_sample_columns(psth)].astype(float)
            self._timestamps[path] = psth["timestamps"].to_numpy(dtype=float)
        return self._trials[path]

    def timestamps(self, *, metric: str, event: str, run: ComparisonRun) -> np.ndarray:
        """The PSTH time axis of one run's event."""
        self.trials(metric=metric, event=event, run=run)
        return self._timestamps[self._paths[metric][event][run.path]]

    def units(self, *, metric: str, event: str, runs: list[ComparisonRun], unit: str) -> pd.DataFrame:
        """One side's units: ``runs``' trials of ``event`` collapsed to one column per unit."""
        if unit == TRIAL_UNIT:
            unit_by_run = None
        elif unit == SESSION_UNIT:
            unit_by_run = {run.path: run.session for run in runs}
        else:
            unit_by_run = {run.path: run.attributes[unit] for run in runs}
        return side_units(
            trials_by_run={run.path: self.trials(metric=metric, event=event, run=run) for run in runs},
            session_by_run={run.path: run.session for run in runs},
            unit_by_run=unit_by_run,
            event=event,
        )


class PsthComparisonsView:
    """The PSTH Comparisons tab over the selected runs.

    Parameters
    ----------
    runs : list of ComparisonRun
        The selected session runs holding PSTH results.
    settings : ComparisonSettings
        How the confidence intervals are computed.
    """

    def __init__(self, *, runs: list[ComparisonRun], settings: ComparisonSettings) -> None:
        self.data = PsthTrials(runs)
        self.settings = settings
        self._results: dict[tuple, pd.DataFrame] = {}
        metrics = self.data.metrics
        self.metric_select = pn.widgets.Select(
            options={METRIC_LABELS[metric]: metric for metric in metrics},
            value=metrics[0],
            width=140,
            margin=CONTROL_MARGIN,
        )
        self.baseline_card = _BaselineCard(view=self)
        self.events_card = _EventsCard(view=self)
        self.sets_card = _SessionSetsCard(view=self)
        self.metric_select.param.watch(lambda event: self._on_metric_change(), "value")

    @property
    def metric(self) -> str:
        """The metric every card shows."""
        return self.metric_select.value

    @property
    def confidence(self) -> int:
        """The intervals' confidence level, in percent."""
        return int(round((1 - self.settings.significance_level) * 100))

    def _on_metric_change(self) -> None:
        for card in (self.baseline_card, self.events_card, self.sets_card):
            card.refresh_events()

    def _bootstrap_arguments(self) -> dict[str, object]:
        return {
            "minimum_consecutive_samples": minimum_consecutive_samples_for(filter_window=self.settings.filter_window),
            "significance_level": self.settings.significance_level,
            "num_resamples": self.settings.num_resamples,
            "rng": np.random.default_rng(BOOTSTRAP_SEED),
        }

    def against_baseline(self, *, event: str, runs: list[ComparisonRun], unit: str) -> pd.DataFrame | int:
        """Test an event against baseline, or return the number of units when there are too few."""
        key = ("baseline", self.metric, event, tuple(run.path for run in runs), unit)
        if key not in self._results:
            units = self.data.units(metric=self.metric, event=event, runs=runs, unit=unit)
            if units.shape[1] < MINIMUM_SAMPLES:
                return units.shape[1]
            self._results[key] = compare_to_baseline(
                units=units,
                timestamps=self.data.timestamps(metric=self.metric, event=event, run=runs[0]),
                **self._bootstrap_arguments(),
            )
        return self._results[key]

    def difference(
        self,
        *,
        event_a: str,
        runs_a: list[ComparisonRun],
        event_b: str,
        runs_b: list[ComparisonRun],
        unit: str,
    ) -> pd.DataFrame | tuple[int, int]:
        """Compare two sides, or return each side's number of units when either has too few."""
        key = (
            "difference",
            self.metric,
            event_a,
            tuple(run.path for run in runs_a),
            event_b,
            tuple(run.path for run in runs_b),
            unit,
        )
        if key not in self._results:
            units_a = self.data.units(metric=self.metric, event=event_a, runs=runs_a, unit=unit)
            units_b = self.data.units(metric=self.metric, event=event_b, runs=runs_b, unit=unit)
            if min(units_a.shape[1], units_b.shape[1]) < MINIMUM_SAMPLES:
                return units_a.shape[1], units_b.shape[1]
            self._results[key] = compare_sides(
                units_a=units_a,
                units_b=units_b,
                timestamps=self.data.timestamps(metric=self.metric, event=event_a, run=runs_a[0]),
                **self._bootstrap_arguments(),
            )
        return self._results[key]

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
            self.sets_card.card,
            sizing_mode="stretch_width",
        )


def _select(*, options: list[str], value: str | None = None, width: int = 220) -> pn.widgets.Select:
    return pn.widgets.Select(options=options, value=value if value in options else options[0], width=width)


def _too_few(counts: tuple[int, ...]) -> str:
    found = " and ".join(str(count) for count in counts)
    return f"_A comparison needs at least {MINIMUM_SAMPLES} units on each side; found {found}._"


class _Card:
    """The parts every comparison card has: a caption, its plots, and recomputing when a control changes."""

    title = ""

    def __init__(self, *, view: PsthComparisonsView) -> None:
        self.view = view
        self.caption = pn.pane.Markdown(sizing_mode="stretch_width")
        self.upper_pane = pn.pane.HoloViews(sizing_mode="stretch_width")
        self.lower_pane = pn.pane.HoloViews(sizing_mode="stretch_width")
        self.unit_select = pn.widgets.Select(width=160, margin=CONTROL_MARGIN)
        self._updating = False

    def _watch(self, *widgets: pn.widgets.Widget) -> None:
        for widget in widgets:
            widget.param.watch(lambda event: self.update(), "value")

    def _set_options(self, select: pn.widgets.Select, options: list[str], preferred: str | None = None) -> None:
        value = select.value if select.value in options else (preferred if preferred in options else None)
        select.options = options
        select.value = value if value is not None else (options[0] if options else None)

    def _set_units(self, options: list[str]) -> None:
        self._set_options(self.unit_select, options, preferred=default_unit(options))
        self.unit_select.disabled = len(options) == 1

    def update(self) -> None:
        if self._updating:
            return
        self._updating = True
        self.card.loading = True
        self._render()
        self.card.loading = False
        self._updating = False

    def _show_message(self, message: str) -> None:
        self.caption.object = message
        self.upper_pane.visible = False
        self.lower_pane.visible = False

    def _show_difference(self, *, result: pd.DataFrame, name_a: str, name_b: str, sessions: int) -> None:
        paired = bool(result["paired"].iloc[0])
        self.caption.object = describe_difference(
            name_a=name_a,
            name_b=name_b,
            unit=self.unit_select.value,
            paired=paired,
            n_a=int(result["n"].iloc[0]),
            n_b=int(result["n_b"].iloc[0]),
            sessions=sessions,
            confidence=self.view.confidence,
        )
        metric = METRIC_LABELS[self.view.metric]
        timestamps = result["timestamps"].to_numpy()
        self.upper_pane.object = build_group_overlay(
            timestamps=timestamps,
            means={name_a: result["mean_a"].to_numpy(), name_b: result["mean_b"].to_numpy()},
            errors={name_a: result["err_a"].to_numpy(), name_b: result["err_b"].to_numpy()},
            value_label=metric,
            title=f"{name_a} and {name_b}",
        )
        self.lower_pane.object = build_significance_panel(
            timestamps=timestamps,
            estimate=result["estimate"].to_numpy(),
            ci_lower=result["ci_lower"].to_numpy(),
            ci_upper=result["ci_upper"].to_numpy(),
            significant=result["significant"].to_numpy(),
            value_label=f"Difference in {metric}",
            estimate_label=f"{name_a} - {name_b}",
            significance_level=float(result["alpha"].iloc[0]),
            title=f"{name_a} - {name_b}",
        )
        self.upper_pane.visible = True
        self.lower_pane.visible = True

    def fields(self) -> list[pn.viewable.Viewable]:
        raise NotImplementedError

    def refresh_events(self) -> None:
        raise NotImplementedError

    def _render(self) -> None:
        raise NotImplementedError

    def _build_card(self) -> None:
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
            body=[self.caption, self.upper_pane, self.lower_pane],
        )
        self.refresh_events()
        self._watch(*[widget for widget in self._controls()], self.unit_select)

    def _controls(self) -> list[pn.widgets.Widget]:
        raise NotImplementedError


class _BaselineCard(_Card):
    title = "Event vs Baseline"

    def __init__(self, *, view: PsthComparisonsView) -> None:
        super().__init__(view=view)
        self.event_select = pn.widgets.Select(width=260, margin=CONTROL_MARGIN)
        self._build_card()

    def fields(self) -> list[pn.viewable.Viewable]:
        return [toolbar_field("Event", self.event_select)]

    def _controls(self) -> list[pn.widgets.Widget]:
        return [self.event_select]

    def refresh_events(self) -> None:
        self._updating = True
        self._set_options(self.event_select, self.view.data.events(self.view.metric))
        self._set_units(
            unit_options(runs=self.view.data.runs_with(metric=self.view.metric, event=self.event_select.value))
        )
        self._updating = False
        self.update()

    def _render(self) -> None:
        event = self.event_select.value
        runs = self.view.data.runs_with(metric=self.view.metric, event=event)
        self._set_units_silently(unit_options(runs=runs))
        unit = self.unit_select.value
        result = self.view.against_baseline(event=event, runs=runs, unit=unit)
        if isinstance(result, int):
            self._show_message(_too_few((result,)))
            return
        self.caption.object = describe_baseline(
            event=event,
            unit=unit,
            n=int(result["n"].iloc[0]),
            sessions=len({run.session for run in runs}),
            confidence=self.view.confidence,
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
        self.lower_pane.visible = False

    def _set_units_silently(self, options: list[str]) -> None:
        if list(self.unit_select.options) != options:
            self._set_units(options)


class _EventsCard(_Card):
    title = "Event A vs Event B"

    def __init__(self, *, view: PsthComparisonsView) -> None:
        super().__init__(view=view)
        self.event_a_select = pn.widgets.Select(width=260, margin=CONTROL_MARGIN)
        self.event_b_select = pn.widgets.Select(width=260, margin=CONTROL_MARGIN)
        self._build_card()

    def fields(self) -> list[pn.viewable.Viewable]:
        return [toolbar_field("Event A", self.event_a_select), toolbar_field("Event B", self.event_b_select)]

    def _controls(self) -> list[pn.widgets.Widget]:
        return [self.event_a_select, self.event_b_select]

    def _runs(self) -> list[ComparisonRun]:
        runs_b = {
            run.path for run in self.view.data.runs_with(metric=self.view.metric, event=self.event_b_select.value)
        }
        runs_a = self.view.data.runs_with(metric=self.view.metric, event=self.event_a_select.value)
        return [run for run in runs_a if run.path in runs_b]

    def refresh_events(self) -> None:
        events = self.view.data.events(self.view.metric)
        self.card.visible = len(events) >= 2
        if not self.card.visible:
            return
        self._updating = True
        self._set_options(self.event_a_select, events)
        # Start on another event at the same recording site, the usual contrast.
        site = self.event_a_select.value.rsplit("_", 1)[-1]
        same_site = [event for event in events if event != self.event_a_select.value and event.endswith(f"_{site}")]
        self._set_options(self.event_b_select, events, preferred=(same_site or events[1:])[0])
        self._set_units(unit_options(runs=self._runs()))
        self._updating = False
        self.update()

    def _render(self) -> None:
        event_a, event_b = self.event_a_select.value, self.event_b_select.value
        if event_a == event_b:
            self._show_message("_Choose two different events._")
            return
        runs = self._runs()
        if not runs:
            self._show_message("_No selected session recorded both events._")
            return
        options = unit_options(runs=runs)
        if list(self.unit_select.options) != options:
            self._set_units(options)
        result = self.view.difference(
            event_a=event_a, runs_a=runs, event_b=event_b, runs_b=runs, unit=self.unit_select.value
        )
        if isinstance(result, tuple):
            self._show_message(_too_few(result))
            return
        self._show_difference(
            result=result, name_a=event_a, name_b=event_b, sessions=len({run.session for run in runs})
        )


class _SessionSetsCard(_Card):
    title = "Group A vs Group B"

    def __init__(self, *, view: PsthComparisonsView) -> None:
        super().__init__(view=view)
        self.column_select = pn.widgets.Select(width=180, margin=CONTROL_MARGIN)
        self.value_a_select = pn.widgets.Select(width=180, margin=CONTROL_MARGIN)
        self.value_b_select = pn.widgets.Select(width=180, margin=CONTROL_MARGIN)
        self.event_select = pn.widgets.Select(width=260, margin=CONTROL_MARGIN)
        self._build_card()

    def fields(self) -> list[pn.viewable.Viewable]:
        return [
            toolbar_field("Group By", self.column_select),
            toolbar_field("Group A", self.value_a_select),
            toolbar_field("Group B", self.value_b_select),
            toolbar_field("Event", self.event_select),
        ]

    def _controls(self) -> list[pn.widgets.Widget]:
        return [self.column_select, self.value_a_select, self.value_b_select, self.event_select]

    def _event_runs(self) -> list[ComparisonRun]:
        return self.view.data.runs_with(metric=self.view.metric, event=self.event_select.value)

    def _refresh_values(self) -> None:
        column = self.column_select.value
        values = sorted({run.attributes[column] for run in self._event_runs()} - {""})
        self._set_options(self.value_a_select, values)
        self._set_options(self.value_b_select, values, preferred=values[1] if len(values) > 1 else None)

    def _sides(self) -> tuple[list[ComparisonRun], list[ComparisonRun]]:
        column = self.column_select.value
        runs = self._event_runs()
        side_a = [run for run in runs if run.attributes[column] == self.value_a_select.value]
        side_b = [run for run in runs if run.attributes[column] == self.value_b_select.value]
        return side_a, side_b

    def refresh_events(self) -> None:
        events = self.view.data.events(self.view.metric)
        self._updating = True
        self._set_options(self.event_select, events)
        columns = split_columns(self._event_runs())
        self.card.visible = bool(columns)
        if not columns:
            self._updating = False
            return
        self._set_options(self.column_select, columns)
        self._refresh_values()
        side_a, side_b = self._sides()
        self._set_units(unit_options(runs=side_a + side_b, excluded=self.column_select.value))
        self._updating = False
        self.update()

    def update(self) -> None:
        if self._updating:
            return
        # A new column or event changes which values and units there are to choose from.
        self._updating = True
        self._refresh_values()
        side_a, side_b = self._sides()
        options = unit_options(runs=side_a + side_b, excluded=self.column_select.value)
        if list(self.unit_select.options) != options:
            self._set_units(options)
        self._updating = False
        super().update()

    def _render(self) -> None:
        value_a, value_b = self.value_a_select.value, self.value_b_select.value
        if value_a == value_b:
            self._show_message("_Choose two different groups._")
            return
        side_a, side_b = self._sides()
        event = self.event_select.value
        result = self.view.difference(
            event_a=event, runs_a=side_a, event_b=event, runs_b=side_b, unit=self.unit_select.value
        )
        if isinstance(result, tuple):
            self._show_message(_too_few(result))
            return
        self._show_difference(
            result=result,
            name_a=value_a,
            name_b=value_b,
            sessions=len({run.session for run in side_a + side_b}),
        )
