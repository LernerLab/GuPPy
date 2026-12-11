"""The Visualization page: one output folder's dashboard at a time, plus the PSTH Comparisons tab."""

from dataclasses import dataclass

import panel as pn

from .parameterized_plotter import build_plotter
from .plot_card import CONTROL_MARGIN, run_folder_width, toolbar_field
from .psth_comparisons_view import (
    ComparisonRun,
    ComparisonSettings,
    PsthComparisonsView,
)
from .visualization_dashboard import VisualizationDashboard

PSTH_COMPARISONS_TAB = "PSTH Comparisons"

# The plotter settings a newly chosen folder's dashboard keeps from the last one, when it offers the same choice.
_CARRIED_PLOTTER_SETTINGS = ("event_selector", "event_selector_heatmap", "y")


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


class VisualizationPage:
    """Step 5's page over every selected output folder.

    With two or more folders, each of the dashboard's own tabs leads its toolbar with an Output Folder dropdown. A
    folder's dashboard is built when it is chosen, so opening the page over a hundred folders reads one folder's
    results. When selected session runs hold PSTH results, a PSTH Comparisons tab follows the dashboard's own tabs.

    Parameters
    ----------
    output_folders : list of OutputFolder
        The folders to offer, in dropdown order. Each holds results the dashboard can show.
    x_min, x_max : float
        Initial x-axis bounds of the PSTH plots, normally the PSTH window.
    comparison_runs : list of ComparisonRun, optional
        The selected session runs holding PSTH results, which the PSTH Comparisons tab draws from.
    comparison_settings : ComparisonSettings, optional
        How the PSTH Comparisons tab computes its confidence intervals; required with ``comparison_runs``.
    """

    def __init__(
        self,
        *,
        output_folders: list[OutputFolder],
        x_min: float,
        x_max: float,
        comparison_runs: list[ComparisonRun] = (),
        comparison_settings: ComparisonSettings | None = None,
    ) -> None:
        self.output_folders = {output_folder.path: output_folder for output_folder in output_folders}
        self.x_min = x_min
        self.x_max = x_max
        self._trailing_tabs = []
        self.comparisons = None
        if comparison_runs:
            self.comparisons = PsthComparisonsView(runs=list(comparison_runs), settings=comparison_settings)
            self._trailing_tabs.append((PSTH_COMPARISONS_TAB, self.comparisons.widget))
        self.dashboard = self._build_dashboard(output_folder=output_folders[0], metric=None)
        self.layout = pn.Column(self.dashboard.tabs, sizing_mode="stretch_width")

    @property
    def name(self) -> str:
        """What the page is called among the homepage's tabs."""
        if len(self.output_folders) == 1:
            (output_folder,) = self.output_folders.values()
            return output_folder.label
        return f"{len(self.output_folders)} Output Folders"

    def _folder_field(self) -> pn.Column:
        """Return an Output Folder toolbar field showing the current folder; choosing another shows its dashboard.

        Each tab holds its own dropdown. Choosing a folder rebuilds every tab, so the dropdowns never need syncing.
        """
        labels = [output_folder.label for output_folder in self.output_folders.values()]
        select = pn.widgets.Select(
            options={output_folder.label: output_folder.path for output_folder in self.output_folders.values()},
            value=self.dashboard_path,
            width=run_folder_width(labels=labels),
            margin=CONTROL_MARGIN,
        )
        select.param.watch(lambda event: self.choose_folder(path=event.new), "value")
        return toolbar_field("Output Folder", select)

    def _build_dashboard(self, *, output_folder: OutputFolder, metric: str | None) -> VisualizationDashboard:
        """Build one folder's dashboard, on ``metric`` when the folder has it, else on its first metric."""
        self.dashboard_path = output_folder.path
        folder_field = self._folder_field if len(self.output_folders) > 1 else None
        if not output_folder.available_metrics:
            return VisualizationDashboard(
                filepath=output_folder.path,
                plotter=None,
                basename=output_folder.label,
                events=[],
                metric=None,
                available_metrics=[],
                trailing_tabs=self._trailing_tabs,
                folder_field=folder_field,
            )
        metric = metric if metric in output_folder.available_metrics else output_folder.available_metrics[0]
        plotter = build_plotter(
            filepath=output_folder.path,
            events=output_folder.events,
            metric=metric,
            x_min=self.x_min,
            x_max=self.x_max,
        )
        return VisualizationDashboard(
            filepath=output_folder.path,
            plotter=plotter,
            basename=output_folder.label,
            events=output_folder.events,
            metric=metric,
            available_metrics=output_folder.available_metrics,
            trailing_tabs=self._trailing_tabs,
            folder_field=folder_field,
        )

    def choose_folder(self, *, path: str) -> None:
        """Show a folder's dashboard on the tab, metric, event and view the last one was showing.

        Parameters
        ----------
        path : str
            One of the page's output folders.
        """
        previous = self.dashboard
        active_name = previous.tab_names[previous.tabs.active]
        self.layout.loading = True
        self.dashboard = self._build_dashboard(output_folder=self.output_folders[path], metric=previous.metric)
        if previous.plotter is not None and self.dashboard.plotter is not None:
            for name in _CARRIED_PLOTTER_SETTINGS:
                value = getattr(previous.plotter, name)
                if value in self.dashboard.plotter.param[name].objects:
                    setattr(self.dashboard.plotter, name, value)
        tabs = self.dashboard.tabs
        if active_name in self.dashboard.tab_names:
            tabs.active = self.dashboard.tab_names.index(active_name)
        self.layout[0] = tabs
        self.layout.loading = False
