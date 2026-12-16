"""PSTH significance testing over an output directory's PSTH results.

Runs inside step 4 for each session run folder and inside Group Analysis for each group
folder. Both hold PSTH files with the same layout, so the same code serves both; only the
meaning of a resampled column differs, a trial in a run folder and a session mean in a
group folder.

Every event is tested against zero automatically. Pairs of events are compared only when
the user names them, since which contrast is worth drawing is a scientific judgement.
"""

import logging
import os
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.io_utils import (
    is_continuous_label,
    make_dir_for_psth_significance,
    recording_sites_for_output_directory,
)
from ..analysis.psth_significance import (
    BOOTSTRAP_SEED,
    MINIMUM_SAMPLES,
    SMALL_SAMPLE_WARNING_THRESHOLD,
    bootstrap_difference_confidence_interval,
    bootstrap_mean_confidence_interval,
    minimum_consecutive_samples_for,
    significant_sample_mask,
)
from ..analysis.standard_io import (
    write_psth_significance_to_csv,
    write_psth_significance_to_hdf5,
)
from ..utils import progress
from ..utils.process_pool import run_starmap
from ..utils.stores_list import read_stores_list
from ..utils.utils import event_labels_for_analysis, is_group_folder, read_Df
from ..utils.validation import (
    validate_comparison_events_available,
    validate_psth_comparisons,
)

logger = logging.getLogger(__name__)

# Columns of a PSTH table that are not resampled: the time axis and the summary columns
# appended by create_Df_for_psth. Binned-trial columns are excluded separately by prefix.
_NON_SAMPLE_COLUMNS = ("timestamps", "mean", "err")
_BIN_COLUMN_PREFIX = "bin_"

# Fraction of a window that may come back without a computable interval before the run is
# worth flagging to the user.
UNCOMPUTABLE_FRACTION_WARNING_THRESHOLD = 0.1

# How many skipped comparisons a single warning names before deferring to the log.
_MAXIMUM_SKIPS_NAMED = 5


def psth_metrics(inputParameters: dict[str, object]) -> list[str]:
    """Return the preprocessed metrics PSTHs were computed for.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``selectForComputePsth``.

    Returns
    -------
    list of str
        Metric prefixes, some of ``"z_score"`` and ``"dff"``.
    """
    selectForComputePsth = inputParameters["selectForComputePsth"]
    if selectForComputePsth == "z_score":
        return ["z_score"]
    if selectForComputePsth == "dff":
        return ["dff"]
    return ["z_score", "dff"]


def psth_sample_columns(psth: pd.DataFrame) -> list[str]:
    """Return the columns of a PSTH table that hold one trial or one group unit each.

    Parameters
    ----------
    psth : pd.DataFrame
        A PSTH table as written by ``create_Df_for_psth``.

    Returns
    -------
    list of str
        Column names, in table order, without the time axis, the summary columns and the
        binned-trial columns.
    """
    # Selected by name rather than position: binned-trial columns sit between the trials
    # and the time axis whenever bin_psth_trials is set.
    return [
        column
        for column in psth.columns
        if column not in _NON_SAMPLE_COLUMNS and not str(column).startswith(_BIN_COLUMN_PREFIX)
    ]


def read_psth_samples(
    *, filepath: str, event: str, recording_site: str, basename: str
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Read one PSTH file's resampling columns and its time axis.

    Parameters
    ----------
    filepath : str
        Output directory holding the PSTH file.
    event : str
        Event label, already sanitized.
    recording_site : str
        Recording site the PSTH belongs to.
    basename : str
        Preprocessed trace name, ``<metric>_<recording_site>``.

    Returns
    -------
    tuple, or None
        ``(samples, timestamps, units)`` where ``samples`` has shape
        ``(num_samples, num_timepoints)`` and ``units`` names each sample: a trial in a run
        folder, a unit such as a subject in a group folder. None when the directory holds no
        PSTH for this combination.
    """
    psth_path = Path(filepath) / (f"{event}_{recording_site}_{basename}.h5")
    if not Path(psth_path).exists():
        return None

    psth = read_Df(filepath, f"{event}_{recording_site}", basename)
    units = psth_sample_columns(psth)
    samples = np.asarray(psth[units], dtype=float).T
    timestamps = np.asarray(psth["timestamps"], dtype=float)

    return samples, timestamps, [str(unit) for unit in units]


def compute_comparison(
    *,
    samples_a: np.ndarray,
    samples_b: np.ndarray | None,
    paired: bool,
    timestamps: np.ndarray,
    minimum_consecutive_samples: int,
    significance_level: float,
    num_resamples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Bootstrap one comparison and mark its significant stretches.

    Parameters
    ----------
    samples_a : np.ndarray
        Resampling columns of the first PSTH, shape ``(num_samples, num_timepoints)``.
    samples_b : np.ndarray or None
        Resampling columns of the second PSTH for a two-sample comparison, or None to
        test ``samples_a`` against zero.
    paired : bool
        Whether row ``i`` of both sets is the same unit, so each unit's difference is
        resampled. Otherwise the two sets are resampled independently.
    timestamps : np.ndarray
        PSTH time axis.
    minimum_consecutive_samples : int
        A significant stretch is kept only if strictly longer than this.
    significance_level : float
        Two-sided alpha the interval is computed at.
    num_resamples : int
        Number of bootstrap resamples each interval is built from.
    rng : np.random.Generator
        Random generator driving the resampling.

    Returns
    -------
    pd.DataFrame
        One row per timepoint, with columns ``timestamps``, ``estimate``, ``ci_lower``,
        ``ci_upper``, ``significant``, ``alpha`` and ``n`` (plus ``n_b`` and ``paired`` when
        two-sample).
    """
    if samples_b is None:
        estimate = np.nanmean(samples_a, axis=0)
        lower, upper = bootstrap_mean_confidence_interval(
            samples=samples_a, rng=rng, significance_level=significance_level, num_resamples=num_resamples
        )
    elif paired:
        differences = samples_a - samples_b
        estimate = np.nanmean(differences, axis=0)
        lower, upper = bootstrap_mean_confidence_interval(
            samples=differences, rng=rng, significance_level=significance_level, num_resamples=num_resamples
        )
    else:
        estimate = np.nanmean(samples_a, axis=0) - np.nanmean(samples_b, axis=0)
        lower, upper = bootstrap_difference_confidence_interval(
            samples_a=samples_a,
            samples_b=samples_b,
            rng=rng,
            significance_level=significance_level,
            num_resamples=num_resamples,
        )

    mask = significant_sample_mask(lower=lower, upper=upper, minimum_consecutive_samples=minimum_consecutive_samples)

    significance = pd.DataFrame(
        {
            "timestamps": timestamps,
            "estimate": estimate,
            "ci_lower": lower,
            "ci_upper": upper,
            "significant": mask.astype(int),
            "alpha": significance_level,
            "n": samples_a.shape[0],
        }
    )
    if samples_b is not None:
        significance["n_b"] = samples_b.shape[0]
        significance["paired"] = int(paired)

    return significance


def comparison_name(*, event_a: str, event_b: str | None, recording_site: str, basename: str) -> str:
    """Build the filename stem identifying a comparison.

    Parameters
    ----------
    event_a : str
        First event label.
    event_b : str or None
        Second event label for a two-sample comparison, or None for a test against zero.
    recording_site : str
        Recording site the comparison was computed for.
    basename : str
        Preprocessed trace name, ``<metric>_<recording_site>``.

    Returns
    -------
    str
        Name passed to the significance writers.
    """
    events = event_a if event_b is None else f"{event_a}_vs_{event_b}"
    return f"{events}_{recording_site}_{basename}"


def execute_one_comparison(
    filepath: str, comparison: tuple[str, str | None, str, str], inputParameters: dict[str, object]
) -> str | None:
    """Compute and write a single PSTH significance comparison.

    Parameters
    ----------
    filepath : str
        Output directory holding the PSTHs, and the parent of the results subdirectory.
    comparison : tuple
        ``(event_a, event_b, recording_site, basename)``; ``event_b`` is None for a test
        against zero.
    inputParameters : dict
        Full pipeline input parameters; uses ``filter_window``, ``psthSignificanceAlpha``
        and ``psthBootstrapResamples``.

    Two events in a group folder are compared paired over the units both PSTHs hold, and
    two events in a run folder unpaired over their trials.

    Returns
    -------
    str or None
        The comparison name and its sample count when too few trials or sessions were
        available to resample, or None when a result was written or this directory holds
        no PSTH for the comparison.
    """
    event_a, event_b, recording_site, basename = comparison

    loaded_a = read_psth_samples(filepath=filepath, event=event_a, recording_site=recording_site, basename=basename)
    if loaded_a is None:
        return None
    samples_a, timestamps, units_a = loaded_a

    samples_b = None
    paired = False
    if event_b is not None:
        loaded_b = read_psth_samples(filepath=filepath, event=event_b, recording_site=recording_site, basename=basename)
        if loaded_b is None:
            return None
        samples_b, _, units_b = loaded_b
        paired = is_group_folder(filepath)
        if paired:
            shared = [unit for unit in units_a if unit in units_b]
            samples_a = samples_a[[units_a.index(unit) for unit in shared]]
            samples_b = samples_b[[units_b.index(unit) for unit in shared]]

    name = comparison_name(event_a=event_a, event_b=event_b, recording_site=recording_site, basename=basename)

    sample_counts = [samples_a.shape[0]] + ([samples_b.shape[0]] if samples_b is not None else [])
    if min(sample_counts) < MINIMUM_SAMPLES:
        logger.warning(
            "Skipping significance for %s: needs at least %s trials or sessions to resample, found %s.",
            name,
            MINIMUM_SAMPLES,
            min(sample_counts),
        )
        return f"{name} (found {min(sample_counts)})"
    if min(sample_counts) < SMALL_SAMPLE_WARNING_THRESHOLD:
        logger.warning(
            "Significance for %s is computed from only %s trials or sessions; the confidence interval is unreliable at "
            "this sample size.",
            name,
            min(sample_counts),
        )

    significance = compute_comparison(
        samples_a=samples_a,
        samples_b=samples_b,
        paired=paired,
        timestamps=timestamps,
        minimum_consecutive_samples=minimum_consecutive_samples_for(filter_window=inputParameters["filter_window"]),
        significance_level=inputParameters["psthSignificanceAlpha"],
        num_resamples=inputParameters["psthBootstrapResamples"],
        rng=np.random.default_rng(BOOTSTRAP_SEED),
    )

    # The sample counts above are per file, but NaN padding at the window edges and
    # artifact removal can leave individual timepoints with too few usable trials to
    # bootstrap. Those come back as a NaN interval and fall out as non-significant, so a
    # largely uncomputable comparison would otherwise look like a confidently blank one.
    uncomputable = float(np.mean(~np.isfinite(significance["ci_lower"].to_numpy())))
    if uncomputable > UNCOMPUTABLE_FRACTION_WARNING_THRESHOLD:
        logger.warning(
            "No confidence interval could be computed for %.0f%% of the window in %s, where too few trials or sessions "
            "overlap. Those timepoints are reported as not significant.",
            uncomputable * 100,
            name,
        )

    output_path = make_dir_for_psth_significance(filepath)
    write_psth_significance_to_hdf5(filepath=output_path, significance=significance, name=name)
    write_psth_significance_to_csv(filepath=output_path, significance=significance, name=name)
    logger.info("Significance for %s computed.", name)

    return None


def plan_comparisons(filepath: str, inputParameters: dict[str, object]) -> list[tuple[str, str | None, str, str]]:
    """Enumerate every comparison to run in one output directory.

    Each event is tested against zero, and each user-named event pair is compared, once
    per recording site and metric present. Pairs are never resolved across recording sites
    or across metrics.

    Parameters
    ----------
    filepath : str
        Output directory: a session run folder or a group folder.
    inputParameters : dict
        Full pipeline input parameters.

    Returns
    -------
    list of tuple
        ``(event_a, event_b, recording_site, basename)`` entries; ``event_b`` is None for
        a test against zero.

    Raises
    ------
    ValueError
        If a named comparison event has no results in this directory.
    """
    store_array = read_stores_list(run_folder=filepath)
    events = [
        event.replace("\\", "_").replace("/", "_")
        for event in event_labels_for_analysis(store_array=store_array, inputParameters=inputParameters)
        if not is_continuous_label(event)
    ]

    comparisons = validate_psth_comparisons(
        comparisons_a=inputParameters["psthComparisonsA"],
        comparisons_b=inputParameters["psthComparisonsB"],
    )
    validate_comparison_events_available(comparisons=comparisons, available_events=events)

    planned = []
    for recording_site in recording_sites_for_output_directory(filepath):
        for metric in psth_metrics(inputParameters):
            basename = f"{metric}_{recording_site}"
            for event in events:
                planned.append((event, None, recording_site, basename))
            for event_a, event_b in comparisons:
                planned.append((event_a, event_b, recording_site, basename))

    return planned


def _report_skipped_comparisons(*, filepath: str, outcomes: list[str | None]) -> None:
    """Warn the user about comparisons that had too few samples to resample.

    The skip is decided inside a pool worker, whose log output the user does not see while
    a step runs. Reporting it through the progress channel puts it in front of them
    instead, since a group of two sessions skips everything and would otherwise leave the
    dashboard looking as though significance testing had never been switched on.

    Parameters
    ----------
    filepath : str
        Output directory the comparisons were run in.
    outcomes : list of (str or None)
        Return values of :func:`execute_one_comparison`, one per planned comparison.
    """
    skipped = [outcome for outcome in outcomes if outcome is not None]
    if not skipped:
        return

    named = skipped[:_MAXIMUM_SKIPS_NAMED]
    detail = ", ".join(named)
    if len(skipped) > len(named):
        detail += f", and {len(skipped) - len(named)} more"

    folder = Path(os.path.normpath(filepath)).name
    message = (
        f"PSTH significance skipped {len(skipped)} of {len(outcomes)} comparison(s) in {folder}: "
        f"the bootstrap needs at least {MINIMUM_SAMPLES} trials or sessions to resample. "
        f"Skipped: {detail}."
    )
    logger.warning(message)
    progress.warn(message)


def execute_compute_psth_significance(filepath: str, inputParameters: dict[str, object]) -> None:
    """Run every PSTH significance comparison for one output directory.

    Parameters
    ----------
    filepath : str
        Output directory: a session run folder or a group folder.
    inputParameters : dict
        Full pipeline input parameters; uses ``computePsthSignificance``,
        ``psthComparisonsA``, ``psthComparisonsB``, ``selectForComputePsth``,
        ``psthSignificanceAlpha``, ``filter_window`` and ``numberOfCores``.
    """
    if not inputParameters["computePsthSignificance"]:
        return

    planned = plan_comparisons(filepath, inputParameters)
    if not planned:
        logger.info("No PSTH results to test for significance in %s.", filepath)
        return

    # Reported rather than refused: how many resamples to spend is the user's call, but
    # below two per tail the requested quantile falls past the most extreme resample, so
    # the interval comes back narrower than the alpha asked for.
    significance_level = inputParameters["psthSignificanceAlpha"]
    num_resamples = inputParameters["psthBootstrapResamples"]
    resamples_per_tail = num_resamples * significance_level / 2
    if resamples_per_tail < 1:
        logger.warning(
            "psthBootstrapResamples=%s cannot resolve a %g two-sided interval: that needs at least %s resamples. The "
            "interval will be narrower than requested.",
            num_resamples,
            significance_level,
            int(np.ceil(2 / significance_level)),
        )

    logger.info("Computing significance for %s comparison(s) in %s...", len(planned), filepath)
    outcomes = run_starmap(
        function=execute_one_comparison,
        arguments=zip(repeat(filepath), planned, repeat(inputParameters)),
        process_count=inputParameters["numberOfCores"],
    )

    _report_skipped_comparisons(filepath=filepath, outcomes=outcomes)
