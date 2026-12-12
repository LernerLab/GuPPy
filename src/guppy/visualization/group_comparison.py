"""Display-time rendering for a comparison of two groups.

Both groups' mean PSTHs are drawn on one plot, each with its standard-error band, so the
two can be read against each other directly, with a bar over the stretches where their
difference is significant. A second plot draws every unit's trace behind each group's mean.
"""

import holoviews as hv
import numpy as np

from .labels import TIME_LABEL
from .palette import PLOT_COLORS, REFERENCE_LINE
from .psth_significance import (
    BAR_HEIGHT_FRACTION,
    SIGNIFICANT_COLOR,
    build_significance_bar,
)


def build_group_overlay(
    *,
    timestamps: np.ndarray,
    means: dict[str, np.ndarray],
    errors: dict[str, np.ndarray],
    value_label: str,
    title: str,
    significant: np.ndarray,
    significance_level: float,
) -> hv.Overlay:
    """Draw several groups' mean PSTHs on one plot, each with its standard-error band, and the significance bar.

    Parameters
    ----------
    timestamps : np.ndarray
        PSTH time axis shared by every group.
    means : dict of str to np.ndarray
        Mean PSTH of each group, keyed by the group's name, in drawing order.
    errors : dict of str to np.ndarray
        Standard error of each group's mean, keyed like ``means``.
    value_label : str
        Y-axis label.
    title : str
        Plot title.
    significant : np.ndarray
        Per-timepoint flags marking where the groups' difference is significant.
    significance_level : float
        Alpha the difference was tested at, named in the legend.

    Returns
    -------
    hv.Overlay
        One band and one curve per group, a zero reference line, and the significance bar.
    """
    timestamps = np.asarray(timestamps, dtype=float)
    layers = []
    for (name, mean), color in zip(means.items(), PLOT_COLORS, strict=False):
        mean = np.asarray(mean, dtype=float)
        error = np.asarray(errors[name], dtype=float)
        layers.append(
            hv.Spread((timestamps, mean, error), kdims=[TIME_LABEL], vdims=[value_label, "err"], label=name).opts(
                fill_alpha=0.25, fill_color=color, line_width=0
            )
        )
        layers.append(
            hv.Curve((timestamps, mean), kdims=[TIME_LABEL], vdims=[value_label], label=name).opts(color=color)
        )
    layers.append(hv.HLine(0).opts(color=REFERENCE_LINE, line_dash="dashed", line_width=1))

    lows = [np.asarray(means[name], dtype=float) - np.asarray(errors[name], dtype=float) for name in means]
    highs = [np.asarray(means[name], dtype=float) + np.asarray(errors[name], dtype=float) for name in means]
    bottom = float(np.nanmin(lows))
    top = float(np.nanmax(highs))
    # Headroom so the significance bar does not sit on top of the traces.
    top = top + (top - bottom) * (BAR_HEIGHT_FRACTION * 2)
    layers.append(
        build_significance_bar(timestamps=timestamps, significant=significant, bottom=bottom, top=top)
        .relabel(f"Significant (alpha = {significance_level:g})")
        .opts(color=SIGNIFICANT_COLOR, line_color=None, show_legend=True)
    )

    return hv.Overlay(layers).opts(
        title=title, ylim=(bottom, top), responsive=True, height=400, legend_position="top_left"
    )


def build_unit_traces(
    *,
    timestamps: np.ndarray,
    traces: dict[str, np.ndarray],
    value_label: str,
    title: str,
    significant: np.ndarray,
    significance_level: float,
) -> hv.Overlay:
    """Draw every unit's PSTH in each group, faint, under the group's mean in the same color, and the significance bar.

    Parameters
    ----------
    timestamps : np.ndarray
        PSTH time axis shared by every group.
    traces : dict of str to np.ndarray
        Each group's unit traces, shape ``(num_units, num_timepoints)``, keyed by the group's name, in
        drawing order.
    value_label : str
        Y-axis label.
    title : str
        Plot title.
    significant : np.ndarray
        Per-timepoint flags marking where the comparison is significant.
    significance_level : float
        Alpha the comparison was tested at, named in the legend.

    Returns
    -------
    hv.Overlay
        Per group, one path per unit then its mean curve, which names the group in the legend, a zero
        reference line, and the significance bar.
    """
    timestamps = np.asarray(timestamps, dtype=float)
    layers = []
    for (name, unit_traces), color in zip(traces.items(), PLOT_COLORS, strict=False):
        unit_traces = np.asarray(unit_traces, dtype=float)
        layers.append(
            hv.Path(
                [np.column_stack([timestamps, trace]) for trace in unit_traces],
                kdims=[TIME_LABEL, value_label],
                label=name,
            ).opts(color=color, line_alpha=0.3, line_width=1)
        )
        layers.append(
            hv.Curve(
                (timestamps, np.nanmean(unit_traces, axis=0)), kdims=[TIME_LABEL], vdims=[value_label], label=name
            ).opts(color=color, line_width=2.5)
        )
    layers.append(hv.HLine(0).opts(color=REFERENCE_LINE, line_dash="dashed", line_width=1))

    bottom = float(min(np.nanmin(unit_traces) for unit_traces in traces.values()))
    top = float(max(np.nanmax(unit_traces) for unit_traces in traces.values()))
    # Headroom so the significance bar does not sit on top of the traces.
    top = top + (top - bottom) * (BAR_HEIGHT_FRACTION * 2)
    layers.append(
        build_significance_bar(timestamps=timestamps, significant=significant, bottom=bottom, top=top)
        .relabel(f"Significant (alpha = {significance_level:g})")
        .opts(color=SIGNIFICANT_COLOR, line_color=None, show_legend=True)
    )
    # Pinned to the window: paths are otherwise padded past it, unlike the window's other plots.
    return hv.Overlay(layers).opts(
        title=title,
        xlim=(float(timestamps[0]), float(timestamps[-1])),
        ylim=(bottom, top),
        responsive=True,
        height=400,
        legend_position="top_left",
    )
