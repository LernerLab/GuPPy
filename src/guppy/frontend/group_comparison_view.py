"""The Group Comparisons tab of the Visualization page.

Reads the tables Group Analysis writes into each ``<name_a>_vs_<name_b>_comparison`` directory.
For the selected comparison, event, recording site and metric it draws both groups' mean PSTHs together
and, when the comparison was tested, the difference between them with its bootstrap
confidence interval and the stretches where it excludes zero.
"""

from pathlib import Path

import numpy as np
import panel as pn
import param

from .plot_card import CONTROL_MARGIN, plot_page, toolbar_field
from .psth_significance_view import metric_label_for
from ..analysis.io_utils import PSTH_SIGNIFICANCE_PREFIX
from ..analysis.standard_io import read_psth_significance_from_hdf5
from ..utils.group_comparisons import read_comparison_manifest
from ..utils.utils import parse_group_name
from ..visualization.group_comparison import build_group_overlay
from ..visualization.psth_significance import build_significance_panel


def comparison_psths(comparison_folder: str) -> list[str]:
    """Return the names of the PSTHs a comparison directory holds results for, sorted.

    Parameters
    ----------
    comparison_folder : str
        A group comparison directory.

    Returns
    -------
    list of str
        Result names, ``<event>_<recording_site>_<metric>_<recording_site>``.
    """
    paths = Path(comparison_folder).glob(PSTH_SIGNIFICANCE_PREFIX + "*.h5")
    return sorted(path.name[len(PSTH_SIGNIFICANCE_PREFIX) : -len(".h5")] for path in paths)


def describe_group_comparison(*, name_a: str, name_b: str, paired: bool, n: int, n_b: int, tested: bool) -> str:
    """Build the caption saying how two groups were compared.

    Parameters
    ----------
    name_a, name_b : str
        The two groups' names, in the order the difference is taken.
    paired : bool
        Whether the groups were compared within shared units.
    n, n_b : int
        Units entering the comparison from each group.
    tested : bool
        Whether a confidence interval was computed for the difference.

    Returns
    -------
    str
        Markdown caption.
    """
    if paired:
        design = f"Paired: the groups share their units, so the {n} units in both are compared within each unit."
    else:
        design = f"Unpaired: the groups share no units, so {n} and {n_b} units are compared as independent samples."
    if not tested:
        return f"**{name_a}** and **{name_b}**. {design} No significance test was computed for this comparison."
    return f"**{name_a}** minus **{name_b}**. {design}"


def comparison_label(comparison_folder: str) -> str:
    """Name a comparison by its compare-by column and its two groups, e.g. ``treatment: drug vs saline``.

    Parameters
    ----------
    comparison_folder : str
        A group comparison directory, ``groups/<column>/<a>_vs_<b>_comparison``.

    Returns
    -------
    str
        The label shown in the Comparison dropdown.
    """
    manifest = read_comparison_manifest(comparison_folder=comparison_folder)
    column = Path(comparison_folder).parent.name
    return f"{column}: {parse_group_name(manifest['group_a'])} vs {parse_group_name(manifest['group_b'])}"


class GroupComparisonView:
    """A comparison and PSTH selector over the results of the group comparisons Group Analysis wrote.

    Parameters
    ----------
    comparison_folders : list of str
        Group comparison directories, each holding at least one result.
    """

    def __init__(self, comparison_folders: list[str]) -> None:
        self.comparison_select = pn.widgets.Select(
            options={comparison_label(folder): folder for folder in comparison_folders},
            value=comparison_folders[0],
            width=320,
            margin=CONTROL_MARGIN,
        )
        self.psth_select = pn.widgets.Select(width=520, margin=CONTROL_MARGIN)
        self.caption = pn.pane.Markdown(width=720)
        self.overlay_pane = pn.pane.HoloViews(sizing_mode="stretch_width")
        self.difference_pane = pn.pane.HoloViews(sizing_mode="stretch_width")
        self._choose_comparison()

        self.comparison_select.param.watch(lambda event: self._choose_comparison(), "value")
        self.psth_select.param.watch(lambda event: self._render(), "value")

    def _choose_comparison(self) -> None:
        self.comparison_folder = self.comparison_select.value
        manifest = read_comparison_manifest(comparison_folder=self.comparison_folder)
        self.name_a = parse_group_name(manifest["group_a"])
        self.name_b = parse_group_name(manifest["group_b"])
        psths = comparison_psths(self.comparison_folder)
        previous = self.psth_select.value
        # Render once here rather than once per change the PSTH watcher would see.
        with param.discard_events(self.psth_select):
            self.psth_select.options = psths
            self.psth_select.value = previous if previous in psths else psths[0]
        self._render()

    def _render(self) -> None:
        result = read_psth_significance_from_hdf5(filepath=self.comparison_folder, name=self.psth_select.value)
        metric = metric_label_for(self.psth_select.value)
        timestamps = result["timestamps"].to_numpy()
        tested = bool(np.isfinite(result["ci_lower"].to_numpy()).any())

        self.caption.object = describe_group_comparison(
            name_a=self.name_a,
            name_b=self.name_b,
            paired=bool(result["paired"].iloc[0]),
            n=int(result["n"].iloc[0]),
            n_b=int(result["n_b"].iloc[0]),
            tested=tested,
        )
        self.overlay_pane.object = build_group_overlay(
            timestamps=timestamps,
            means={self.name_a: result["mean_a"].to_numpy(), self.name_b: result["mean_b"].to_numpy()},
            errors={self.name_a: result["err_a"].to_numpy(), self.name_b: result["err_b"].to_numpy()},
            value_label=metric,
            title=self.psth_select.value,
        )
        self.difference_pane.visible = tested
        if tested:
            self.difference_pane.object = build_significance_panel(
                timestamps=timestamps,
                estimate=result["estimate"].to_numpy(),
                ci_lower=result["ci_lower"].to_numpy(),
                ci_upper=result["ci_upper"].to_numpy(),
                significant=result["significant"].to_numpy(),
                value_label=f"Difference in {metric}",
                estimate_label=f"{self.name_a} - {self.name_b}",
                significance_level=float(result["alpha"].iloc[0]),
                title=f"{self.name_a} - {self.name_b}",
            )

    @property
    def widget(self) -> pn.Column:
        """The composed selectors, caption and plots."""
        return plot_page(
            note="Two groups' mean PSTHs, and where the difference between them departs from zero.",
            fields=[toolbar_field("Comparison", self.comparison_select), toolbar_field("PSTH", self.psth_select)],
            body=[self.caption, self.overlay_pane, self.difference_pane],
        )
