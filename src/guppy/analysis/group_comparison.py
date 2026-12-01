"""Compare the mean PSTHs of two groups.

Each group's PSTH holds one column per independent unit: a subject once sessions are
averaged within subjects, otherwise a member run. Units are named, and the names decide the
design. Two groups that share units hold the same animals measured twice, such as drug and
control sessions of the same subjects, and are compared paired, on each unit's difference.
Groups with no unit in common, such as males and females, are compared unpaired.
"""

import math

import numpy as np
import pandas as pd

from .psth_significance import (
    bootstrap_difference_confidence_interval,
    bootstrap_mean_confidence_interval,
    significant_sample_mask,
)

PAIRED = "paired"
UNPAIRED = "unpaired"


def comparison_design(*, units_a: list[str], units_b: list[str]) -> str:
    """
    Return whether two groups are compared paired or unpaired.

    Parameters
    ----------
    units_a, units_b : list of str
        Names of each group's units.

    Returns
    -------
    str
        ``"paired"`` when the groups share at least one unit, ``"unpaired"`` otherwise.
    """
    return PAIRED if set(units_a) & set(units_b) else UNPAIRED


def unpaired_units(*, units_a: list[str], units_b: list[str]) -> list[str]:
    """
    Return the units of a paired comparison that appear in only one of the two groups.

    Parameters
    ----------
    units_a, units_b : list of str
        Names of each group's units.

    Returns
    -------
    list of str
        Units without a partner, ``units_a``'s first and then ``units_b``'s, each in its own
        order. Empty for an unpaired comparison.
    """
    if comparison_design(units_a=units_a, units_b=units_b) == UNPAIRED:
        return []
    return [unit for unit in units_a if unit not in units_b] + [unit for unit in units_b if unit not in units_a]


def _mean_and_standard_error(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # The same standard error create_Df_for_psth writes for a group's ``err`` column, so the
    # band drawn for each group matches the one on that group's own dashboard.
    mean = np.nanmean(samples, axis=0)
    standard_error = np.nanstd(samples, axis=0) / math.sqrt(samples.shape[0])
    return mean, standard_error


def compare_group_psths(
    *,
    psth_a: pd.DataFrame,
    psth_b: pd.DataFrame,
    timestamps: np.ndarray,
    compute_interval: bool,
    minimum_consecutive_samples: int,
    significance_level: float,
    num_resamples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Compare two groups' PSTHs at every timepoint.

    A paired comparison keeps only the units both groups hold and resamples each unit's
    difference ``a - b``. An unpaired comparison resamples the two groups independently.
    Either way the interval is a BCa bootstrap interval on the difference of means.

    Parameters
    ----------
    psth_a, psth_b : pd.DataFrame
        One column per unit, named by the unit, one row per timepoint.
    timestamps : np.ndarray
        PSTH time axis shared by both groups.
    compute_interval : bool
        Whether to bootstrap the confidence interval. Without it the interval columns hold
        NaN and no timepoint is significant.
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
    pd.DataFrame
        One row per timepoint with columns ``timestamps``, ``mean_a``, ``err_a``,
        ``mean_b``, ``err_b``, ``estimate``, ``ci_lower``, ``ci_upper``, ``significant``,
        ``alpha``, ``n``, ``n_b`` and ``paired``. The group means and errors are over the
        units that entered the comparison.
    """
    units_a = [str(unit) for unit in psth_a.columns]
    units_b = [str(unit) for unit in psth_b.columns]
    paired = comparison_design(units_a=units_a, units_b=units_b) == PAIRED
    if paired:
        shared = [unit for unit in units_a if unit in units_b]
        samples_a = np.asarray(psth_a[shared], dtype=float).T
        samples_b = np.asarray(psth_b[shared], dtype=float).T
    else:
        samples_a = np.asarray(psth_a, dtype=float).T
        samples_b = np.asarray(psth_b, dtype=float).T

    mean_a, err_a = _mean_and_standard_error(samples_a)
    mean_b, err_b = _mean_and_standard_error(samples_b)

    if paired:
        differences = samples_a - samples_b
        estimate = np.nanmean(differences, axis=0)
    else:
        estimate = mean_a - mean_b

    num_timepoints = len(timestamps)
    lower, upper = np.full(num_timepoints, np.nan), np.full(num_timepoints, np.nan)
    if compute_interval and paired:
        lower, upper = bootstrap_mean_confidence_interval(
            samples=differences, rng=rng, num_resamples=num_resamples, significance_level=significance_level
        )
    elif compute_interval:
        lower, upper = bootstrap_difference_confidence_interval(
            samples_a=samples_a,
            samples_b=samples_b,
            rng=rng,
            num_resamples=num_resamples,
            significance_level=significance_level,
        )
    mask = significant_sample_mask(lower=lower, upper=upper, minimum_consecutive_samples=minimum_consecutive_samples)

    return pd.DataFrame(
        {
            "timestamps": timestamps,
            "mean_a": mean_a,
            "err_a": err_a,
            "mean_b": mean_b,
            "err_b": err_b,
            "estimate": estimate,
            "ci_lower": lower,
            "ci_upper": upper,
            "significant": mask.astype(int),
            "alpha": significance_level,
            "n": samples_a.shape[0],
            "n_b": samples_b.shape[0],
            "paired": int(paired),
        }
    )
