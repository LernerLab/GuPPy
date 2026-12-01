"""Display-time rendering for a comparison of two groups.

Both groups' mean PSTHs are drawn on one plot, each with its standard-error band, so the
two can be read against each other directly.
"""

import holoviews as hv
import numpy as np

from .labels import TIME_LABEL
from .palette import PLOT_COLORS, REFERENCE_LINE


def build_group_overlay(
    *,
    timestamps: np.ndarray,
    means: dict[str, np.ndarray],
    errors: dict[str, np.ndarray],
    value_label: str,
    title: str,
) -> hv.Overlay:
    """Draw several groups' mean PSTHs on one plot, each with its standard-error band.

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

    Returns
    -------
    hv.Overlay
        One band and one curve per group, and a zero reference line.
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

    return hv.Overlay(layers).opts(title=title, responsive=True, height=400, legend_position="top_left")
