"""Compare averaged groups with each other.

Runs at the end of Group Analysis whenever two or more groups are analyzed together, and
compares every pair of them. A comparison is written to its own directory,
``<name_a>_vs_<name_b>_comparison`` beside the groups, holding one table per event,
recording site and metric that both groups hold a PSTH for. Each table carries both groups'
mean PSTHs and, when PSTH significance is switched on, a bootstrap confidence interval on
their difference.

Whether a comparison is paired is read off the groups themselves: groups whose PSTH columns
name the same units (subjects, once sessions are averaged within subjects) are compared
within those units, and groups with no unit in common are compared as independent samples.
"""

import logging
import shutil
from itertools import combinations, repeat
from pathlib import Path

import numpy as np

from .psth_significance import comparison_name, psth_metrics, psth_sample_columns
from ..analysis.group_comparison import (
    PAIRED,
    compare_group_psths,
    comparison_design,
    unpaired_units,
)
from ..analysis.io_utils import (
    is_continuous_label,
    recording_sites_for_output_directory,
)
from ..analysis.psth_significance import (
    BOOTSTRAP_SEED,
    MINIMUM_SAMPLES,
    minimum_consecutive_samples_for,
)
from ..analysis.standard_io import (
    write_psth_significance_to_csv,
    write_psth_significance_to_hdf5,
)
from ..utils import progress
from ..utils.group_comparisons import comparison_folder_for, write_comparison_manifest
from ..utils.process_pool import run_starmap
from ..utils.stores_list import read_stores_list
from ..utils.utils import parse_group_name, read_Df

logger = logging.getLogger(__name__)

# How many skipped tests a single warning names before deferring to the log.
_MAXIMUM_SKIPS_NAMED = 5


def _averaged_events(group_folder: str) -> list[str]:
    store_labels = read_stores_list(run_folder=group_folder)[1, :]
    return [label.replace("\\", "_").replace("/", "_") for label in store_labels if not is_continuous_label(str(label))]


def plan_group_comparison(
    *, group_folder_a: str, group_folder_b: str, inputParameters: dict[str, object]
) -> list[tuple[str, str, str]]:
    """Enumerate the PSTHs two groups can be compared on.

    Parameters
    ----------
    group_folder_a, group_folder_b : str
        The two group directories.
    inputParameters : dict
        Full pipeline input parameters; uses ``selectForComputePsth``.

    Returns
    -------
    list of tuple of str
        ``(event, recording_site, basename)`` for every combination both groups hold a PSTH
        file for, in group ``a``'s event order.
    """
    events_b = set(_averaged_events(group_folder_b))
    sites_b = set(recording_sites_for_output_directory(group_folder_b))
    planned = []
    for recording_site in recording_sites_for_output_directory(group_folder_a):
        if recording_site not in sites_b:
            continue
        for metric in psth_metrics(inputParameters):
            basename = f"{metric}_{recording_site}"
            for event in _averaged_events(group_folder_a):
                if event not in events_b:
                    continue
                filename = f"{event}_{recording_site}_{basename}.h5"
                if (Path(group_folder_a) / filename).exists() and (Path(group_folder_b) / filename).exists():
                    planned.append((event, recording_site, basename))
    return planned


def compare_one_psth(
    group_folder_a: str,
    group_folder_b: str,
    comparison_folder: str,
    psth: tuple[str, str, str],
    inputParameters: dict[str, object],
) -> dict[str, object]:
    """Compare two groups on one PSTH and write the result.

    Parameters
    ----------
    group_folder_a, group_folder_b : str
        The two group directories.
    comparison_folder : str
        Directory the result table is written to.
    psth : tuple of str
        ``(event, recording_site, basename)`` naming the PSTH both groups hold.
    inputParameters : dict
        Full pipeline input parameters; uses ``computePsthSignificance``, ``filter_window``,
        ``psthSignificanceAlpha`` and ``psthBootstrapResamples``.

    Returns
    -------
    dict
        ``"name"``: the result's name; ``"unpaired_units"``: units of a paired comparison
        that only one group holds; ``"skipped"``: a description of the significance test
        when too few units were left to resample it, otherwise None.

    Raises
    ------
    ValueError
        If the two groups' PSTHs do not share a time axis.
    """
    event, recording_site, basename = psth
    table_a = read_Df(group_folder_a, f"{event}_{recording_site}", basename)
    table_b = read_Df(group_folder_b, f"{event}_{recording_site}", basename)
    timestamps = np.asarray(table_a["timestamps"], dtype=float)
    if not np.array_equal(timestamps, np.asarray(table_b["timestamps"], dtype=float)):
        raise ValueError(
            f"Groups '{parse_group_name(group_folder_a)}' and '{parse_group_name(group_folder_b)}' have different "
            f"PSTH time axes for {event} at {recording_site}, so they cannot be compared. Run Step 4 with the same "
            f"PSTH window (nSecPrev, nSecPost) for every member of both groups, then re-run Group Analysis."
        )

    psth_a = table_a[psth_sample_columns(table_a)]
    psth_b = table_b[psth_sample_columns(table_b)]
    units_a = [str(unit) for unit in psth_a.columns]
    units_b = [str(unit) for unit in psth_b.columns]
    unmatched = unpaired_units(units_a=units_a, units_b=units_b)
    if comparison_design(units_a=units_a, units_b=units_b) == PAIRED:
        sample_counts = [len([unit for unit in units_a if unit in units_b])] * 2
    else:
        sample_counts = [len(units_a), len(units_b)]

    name = comparison_name(event_a=event, event_b=None, recording_site=recording_site, basename=basename)
    skipped = None
    compute_interval = bool(inputParameters["computePsthSignificance"])
    if compute_interval and min(sample_counts) < MINIMUM_SAMPLES:
        skipped = f"{name} (found {min(sample_counts)})"
        compute_interval = False

    result = compare_group_psths(
        psth_a=psth_a,
        psth_b=psth_b,
        timestamps=timestamps,
        compute_interval=compute_interval,
        minimum_consecutive_samples=minimum_consecutive_samples_for(filter_window=inputParameters["filter_window"]),
        significance_level=inputParameters["psthSignificanceAlpha"],
        num_resamples=inputParameters["psthBootstrapResamples"],
        rng=np.random.default_rng(BOOTSTRAP_SEED),
    )
    write_psth_significance_to_hdf5(filepath=comparison_folder, significance=result, name=name)
    write_psth_significance_to_csv(filepath=comparison_folder, significance=result, name=name)

    return {"name": name, "unpaired_units": unmatched, "skipped": skipped}


def _report_comparison_warnings(*, comparison_folder: str, outcomes: list[dict[str, object]]) -> None:
    folder = Path(comparison_folder).name
    unmatched = sorted({unit for outcome in outcomes for unit in outcome["unpaired_units"]})
    if unmatched:
        message = (
            f"{folder} compares the same units in both groups, so it is paired. These units are in only one of "
            f"the two groups and were left out of the comparison: {', '.join(unmatched)}."
        )
        logger.warning(message)
        progress.warn(message)

    skipped = [outcome["skipped"] for outcome in outcomes if outcome["skipped"] is not None]
    if skipped:
        named = skipped[:_MAXIMUM_SKIPS_NAMED]
        detail = ", ".join(named)
        if len(skipped) > len(named):
            detail += f", and {len(skipped) - len(named)} more"
        message = (
            f"{folder} has no significance test for {len(skipped)} of {len(outcomes)} PSTH(s): the bootstrap needs "
            f"at least {MINIMUM_SAMPLES} units in each group to resample. The two groups are still drawn together. "
            f"Untested: {detail}."
        )
        logger.warning(message)
        progress.warn(message)


def compare_two_groups(*, group_folder_a: str, group_folder_b: str, inputParameters: dict[str, object]) -> str:
    """Compare two averaged groups on every PSTH they share.

    Parameters
    ----------
    group_folder_a, group_folder_b : str
        The two group directories, already filled by Group Analysis. Differences are taken
        as ``a - b``.
    inputParameters : dict
        Full pipeline input parameters.

    Returns
    -------
    str
        The comparison directory, recreated from scratch.
    """
    comparison_folder = comparison_folder_for(group_folder_a=group_folder_a, group_folder_b=group_folder_b)
    if Path(comparison_folder).exists():
        shutil.rmtree(comparison_folder)
    Path(comparison_folder).mkdir(parents=True)
    write_comparison_manifest(
        comparison_folder=comparison_folder, group_folder_a=group_folder_a, group_folder_b=group_folder_b
    )

    planned = plan_group_comparison(
        group_folder_a=group_folder_a, group_folder_b=group_folder_b, inputParameters=inputParameters
    )
    if not planned:
        message = (
            f"Groups '{parse_group_name(group_folder_a)}' and '{parse_group_name(group_folder_b)}' share no event "
            f"and recording site with a PSTH, so there is nothing to compare."
        )
        logger.warning(message)
        progress.warn(message)
        return comparison_folder

    logger.info("Comparing %s PSTH(s) between %s and %s...", len(planned), group_folder_a, group_folder_b)
    outcomes = run_starmap(
        function=compare_one_psth,
        arguments=zip(
            repeat(group_folder_a), repeat(group_folder_b), repeat(comparison_folder), planned, repeat(inputParameters)
        ),
        process_count=inputParameters["numberOfCores"],
    )
    _report_comparison_warnings(comparison_folder=comparison_folder, outcomes=outcomes)
    return comparison_folder


def group_pairs(group_folders: list[str]) -> list[tuple[str, str]]:
    """Return every pair of groups made by the same compare-by column.

    Parameters
    ----------
    group_folders : list of str
        The groups analyzed together, ``groups/<column>/<value>_group``.

    Returns
    -------
    list of tuple of str
        Each unordered pair of groups sharing a parent directory once, the group whose name sorts first leading,
        so Group Analysis and Step 5 name a pair's comparison directory the same way.
    """
    return [
        (group_folder_a, group_folder_b)
        for group_folder_a, group_folder_b in combinations(sorted(group_folders, key=parse_group_name), 2)
        if Path(group_folder_a).parent == Path(group_folder_b).parent
    ]


def compare_groups(*, group_folders: list[str], inputParameters: dict[str, object]) -> None:
    """Compare every pair of the given groups.

    Parameters
    ----------
    group_folders : list of str
        Group directories already filled by Group Analysis.
    inputParameters : dict
        Full pipeline input parameters.
    """
    for group_folder_a, group_folder_b in group_pairs(group_folders):
        compare_two_groups(
            group_folder_a=group_folder_a, group_folder_b=group_folder_b, inputParameters=inputParameters
        )
        progress.advance()
