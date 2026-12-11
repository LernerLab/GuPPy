"""Compare PSTHs at a chosen unit of analysis.

A comparison has one or two sides, each a set of trials from some sessions' runs. The unit of
analysis decides what counts as one independent sample: a trial, a session, or any value of a
session-table column such as the subject. Trials are averaged into their run, and runs into
their unit, so every unit contributes one trace. Two sides that hold the same units are compared
paired, on each unit's difference.
"""

import math

import numpy as np
import pandas as pd

from .group_comparison import compare_group_psths
from .nested_average import average_within_units
from .psth_significance import (
    bootstrap_mean_confidence_interval,
    significant_sample_mask,
)


def side_units(
    *,
    trials_by_run: dict[str, pd.DataFrame],
    session_by_run: dict[str, str],
    unit_by_run: dict[str, str] | None,
    event: str,
) -> pd.DataFrame:
    """Collapse one side's trials into one column per unit of analysis.

    Parameters
    ----------
    trials_by_run : dict of str to pandas.DataFrame
        Each run's trials, one column per trial named by its event time, one row per PSTH timepoint.
    session_by_run : dict of str to str
        Each run's session.
    unit_by_run : dict of str to str, or None
        Each run's unit, such as its session or subject. None makes every trial its own unit.
    event : str
        The event the trials belong to. It names trial units, so trials of two different events are
        never taken for the same unit.

    Returns
    -------
    pandas.DataFrame
        One column per unit, named by the unit, one row per PSTH timepoint.
    """
    if unit_by_run is None:
        return pd.concat(
            [
                trials.rename(columns=lambda trial, run=run: f"{session_by_run[run]} {event} {trial}")
                for run, trials in trials_by_run.items()
            ],
            axis=1,
        )
    run_means = pd.DataFrame({run: trials.mean(axis=1) for run, trials in trials_by_run.items()})
    return average_within_units(
        member_values=run_means, member_keys={run: (unit_by_run[run],) for run in run_means.columns}
    )


def compare_to_baseline(
    *,
    units: pd.DataFrame,
    timestamps: np.ndarray,
    minimum_consecutive_samples: int,
    significance_level: float,
    num_resamples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Test a PSTH's mean across units against zero at every timepoint.

    Parameters
    ----------
    units : pandas.DataFrame
        One column per unit, one row per timepoint.
    timestamps : np.ndarray
        PSTH time axis.
    minimum_consecutive_samples : int
        A significant stretch is kept only if strictly longer than this.
    significance_level : float
        Two-sided alpha the interval is computed at.
    num_resamples : int
        Number of bootstrap resamples.
    rng : np.random.Generator
        Random generator driving the resampling.

    Returns
    -------
    pandas.DataFrame
        One row per timepoint with columns ``timestamps``, ``estimate`` (the mean), ``err`` (its
        standard error), ``ci_lower``, ``ci_upper``, ``significant``, ``alpha`` and ``n``.
    """
    samples = np.asarray(units, dtype=float).T
    lower, upper = bootstrap_mean_confidence_interval(
        samples=samples, rng=rng, num_resamples=num_resamples, significance_level=significance_level
    )
    mask = significant_sample_mask(lower=lower, upper=upper, minimum_consecutive_samples=minimum_consecutive_samples)
    return pd.DataFrame(
        {
            "timestamps": timestamps,
            "estimate": np.nanmean(samples, axis=0),
            "err": np.nanstd(samples, axis=0) / math.sqrt(samples.shape[0]),
            "ci_lower": lower,
            "ci_upper": upper,
            "significant": mask.astype(int),
            "alpha": significance_level,
            "n": samples.shape[0],
        }
    )


def compare_sides(
    *,
    units_a: pd.DataFrame,
    units_b: pd.DataFrame,
    timestamps: np.ndarray,
    minimum_consecutive_samples: int,
    significance_level: float,
    num_resamples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Compare two sides' PSTHs at every timepoint, paired when they share units.

    Parameters
    ----------
    units_a, units_b : pandas.DataFrame
        One column per unit, named by the unit, one row per timepoint.
    timestamps : np.ndarray
        PSTH time axis.
    minimum_consecutive_samples : int
        A significant stretch is kept only if strictly longer than this.
    significance_level : float
        Two-sided alpha the interval is computed at.
    num_resamples : int
        Number of bootstrap resamples.
    rng : np.random.Generator
        Random generator driving the resampling.

    Returns
    -------
    pandas.DataFrame
        The columns :func:`guppy.analysis.group_comparison.compare_group_psths` returns.
    """
    return compare_group_psths(
        psth_a=units_a,
        psth_b=units_b,
        timestamps=timestamps,
        compute_interval=True,
        minimum_consecutive_samples=minimum_consecutive_samples,
        significance_level=significance_level,
        num_resamples=num_resamples,
        rng=rng,
    )
