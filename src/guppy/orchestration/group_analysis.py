"""Group Analysis step: average an event's results across a named set of output runs.

A group is a named output directory, ``<destination>/<group_name>_group``, holding the
same filename patterns as a run folder with one column per member in place of one column
per trial. A member is a run folder, or the recording sites of one animal within a run folder
that holds several. The group is produced from run folders that already carry Step-4 results — the
step averages what its members have and computes nothing from raw traces.

The group directory is run-folder-shaped for the consumers that read PSTH outputs
(Step 5), but not for the steps that need raw traces; the ``_group`` marker contains no
``_output_``, so ``discover_run_folders`` can never return one.
"""

import json
import logging
import shutil
from pathlib import Path

import numpy as np

from .psth_significance import execute_compute_psth_significance
from .save_parameters import build_analysis_parameters, write_analysis_parameters
from ..analysis.group_tables import stack_member_tables, summarize_member_tables
from ..analysis.io_utils import CONTROL_PREFIX, SIGNAL_PREFIX, is_continuous_label
from ..analysis.psth_average import average_psth_for_group
from ..analysis.standard_io import (
    read_covariate_correlations_from_hdf5,
    read_tonic_from_hdf5,
    write_group_table,
)
from ..analysis.transients_average import average_transients_for_group
from ..utils import progress
from ..utils.completed_steps import clear_step_completion, record_step_completion
from ..utils.progress import step_error_handler
from ..utils.stores_list import read_stores_list, write_stores_list
from ..utils.utils import (
    GROUP_MEMBERS_FILENAME,
    GroupMember,
    event_labels_for_analysis,
    group_member_run_folders,
    parse_group_name,
    parse_session_basename,
    read_group_members,
)
from ..utils.validation import (
    validate_group_folders_selected,
    validate_group_member_run_folders,
)

logger = logging.getLogger(__name__)


def _member_run_sites(*, member: GroupMember) -> dict[str, str]:
    """Return the group name of each recording site a member covers, keyed by its run site name.

    Parameters
    ----------
    member : GroupMember
        A group's member.

    Returns
    -------
    dict of str to str
        Group site name keyed by the run's site name, read from the run's control and signal
        store labels.
    """
    labels = read_stores_list(run_folder=member.run_folder)[1, :]
    run_sites = sorted(
        {
            label[len(prefix) :]
            for label in labels
            for prefix in (CONTROL_PREFIX, SIGNAL_PREFIX)
            if label.startswith(prefix)
        }
    )
    return member.group_sites(run_sites)


def _validate_group_member_recording_sites(*, members: list[GroupMember]) -> None:
    """Check that every member's recording sites can be averaged without ambiguity.

    Members may cover different recording sites: each group site is averaged over the
    members holding it. What must hold is that a member covering some of its run's sites
    names sites the run has, gives each a distinct group name, and that no recording site
    is covered by two members.

    Parameters
    ----------
    members : list of GroupMember
        The group's members.

    Raises
    ------
    ValueError
        When a member covers no recording site, names a site its run does not have, maps two
        sites onto one group name, or covers a site another member of the same run covers.
    """
    covered_by = {}
    for member in members:
        run_name = parse_session_basename(member.run_folder)
        run_sites = _member_run_sites(member=GroupMember(run_folder=member.run_folder))
        if member.recording_sites is not None:
            unknown = sorted(set(member.recording_sites) - set(run_sites))
            if unknown:
                raise ValueError(
                    f"A member of the group covers recording sites {unknown} of {run_name}, but that run's "
                    f"recording sites are {sorted(run_sites)}. Name the sites as they are labeled in Label Stores."
                )
            group_names = list(member.recording_sites.values())
            if len(set(group_names)) < len(group_names):
                raise ValueError(
                    f"A member of the group from {run_name} gives two of its recording sites the same name: "
                    f"{member.recording_sites}. Each site of one animal needs its own name in the group."
                )
        covered_sites = _member_run_sites(member=member)
        if not covered_sites:
            raise ValueError(
                f"A member of the group from {run_name} covers no recording site. Its run has no control or "
                "signal store, or the member names none of the run's sites."
            )
        for site in covered_sites:
            if (member.run_folder, site) in covered_by:
                raise ValueError(
                    f"Recording site '{site}' of {run_name} belongs to two members of the group. A site that "
                    "is in a group belongs to exactly one animal, so list it for one member only."
                )
            covered_by[(member.run_folder, site)] = member

    members_by_site = {}
    for member in members:
        for group_site in _member_run_sites(member=member).values():
            members_by_site.setdefault(group_site, []).append(member)
    for group_site, site_members in sorted(members_by_site.items()):
        if len(site_members) < len(members):
            logger.warning(
                "Recording site '%s' is averaged over %s of the group's %s members; the others do not record it.",
                group_site,
                len(site_members),
                len(members),
            )


def _member_sites_with_results(*, members: list[GroupMember], prefix: str) -> dict[str, list[tuple[GroupMember, str]]]:
    """Return, for each group recording site, the members holding a ``<prefix><site>.h5`` result for it.

    Parameters
    ----------
    members : list of GroupMember
        The group's members.
    prefix : str
        Result filename prefix, e.g. ``"tonic_"``.

    Returns
    -------
    dict of str to list of (GroupMember, str)
        Each member holding the result and the run site it holds it under, keyed by group
        site name in sorted order. Empty when no member holds the result at all.

    Raises
    ------
    ValueError
        When some members recording a site hold the result for it and others do not.
    """
    results = {}
    recorded_by = {}
    for member in members:
        run_folder = Path(member.run_folder)
        for run_site, group_site in _member_run_sites(member=member).items():
            recorded_by.setdefault(group_site, []).append(member)
            if (run_folder / f"{prefix}{run_site}.h5").exists():
                results.setdefault(group_site, []).append((member, run_site))

    for group_site, holders in results.items():
        holding_members = [member for member, _ in holders]
        missing = [member for member in recorded_by[group_site] if member not in holding_members]
        if missing:
            missing_lines = "\n".join(f"  - {parse_session_basename(member.run_folder)}" for member in missing)
            raise ValueError(
                f"Group analysis found {prefix}{group_site}.h5 in some member runs recording '{group_site}' "
                f"but not in:\n{missing_lines}\n"
                "A group summarizes a result only when every member recording the site holds it. Produce the "
                "result for these runs, or remove them from the group's member selection."
            )
    return dict(sorted(results.items()))


def _validate_tonic_epochs_consistent_for_group(*, tonic_sites: dict[str, list[tuple[GroupMember, str]]]) -> None:
    """Check that every member defines the same tonic epoch labels for each recording site.

    Parameters
    ----------
    tonic_sites : dict of str to list of (GroupMember, str)
        Members holding tonic means for each group recording site, with their run site name.

    Raises
    ------
    ValueError
        When the members disagree on the epoch labels of a recording site.
    """
    for site, holders in tonic_sites.items():
        per_member_epochs = [
            (member, tuple(sorted(read_tonic_from_hdf5(member.run_folder, run_site).index)))
            for member, run_site in holders
        ]
        if len({epochs for _, epochs in per_member_epochs}) <= 1:
            continue
        member_lines = "\n".join(
            f"  - {parse_session_basename(member.run_folder)}: {', '.join(epochs)}"
            for member, epochs in per_member_epochs
        )
        raise ValueError(
            f"Group analysis requires every member run to share the same tonic epoch labels, but "
            f"the members disagree for recording site '{site}':\n"
            f"{member_lines}\n"
            "Rename the epochs in Tonic Analysis so they match, or remove the mismatched run from the "
            "group's member selection."
        )


def _validate_covariate_correlations_consistent_for_group(
    *, covariate_sites: dict[str, list[tuple[GroupMember, str]]]
) -> None:
    """Check that every member's covariate correlations are comparable.

    Members must have used the same binned-metrics bin width and correlated the same
    (metric, covariate) pairs at every recording site.

    Parameters
    ----------
    covariate_sites : dict of str to list of (GroupMember, str)
        Members holding covariate correlations for each group recording site, with their run
        site name.

    Raises
    ------
    ValueError
        When the members used different bin widths or correlated different pairs.
    """
    run_folders = list(
        dict.fromkeys(member.run_folder for holders in covariate_sites.values() for member, _ in holders)
    )
    per_member_width = {}
    for run_folder in run_folders:
        with (Path(run_folder) / "GuPPyParamtersUsed.json").open() as parameters_file:
            per_member_width[run_folder] = json.load(parameters_file)["binnedMetricsWidth"]
    if len(set(per_member_width.values())) > 1:
        member_lines = "\n".join(
            f"  - {parse_session_basename(run_folder)}: {width} s" for run_folder, width in per_member_width.items()
        )
        raise ValueError(
            "Group analysis requires every member run's covariate correlations to use the same "
            f"binnedMetricsWidth, but the members differ:\n{member_lines}\n"
            "Re-run Step 4 with one bin width for every member, or remove the mismatched run from the "
            "group's member selection."
        )

    for site, holders in covariate_sites.items():
        per_member_pairs = []
        for member, run_site in holders:
            correlations = read_covariate_correlations_from_hdf5(filepath=member.run_folder, recording_site=run_site)
            per_member_pairs.append(
                (member, tuple(sorted(zip(correlations["metric"], correlations["covariate"], strict=True))))
            )
        if len({pairs for _, pairs in per_member_pairs}) <= 1:
            continue
        member_lines = "\n".join(
            f"  - {parse_session_basename(member.run_folder)}: "
            f"metrics {', '.join(sorted({metric for metric, _ in pairs}))}; "
            f"covariates {', '.join(sorted({covariate for _, covariate in pairs}))}"
            for member, pairs in per_member_pairs
        )
        raise ValueError(
            "Group analysis requires every member run to correlate the same behavioral covariates "
            f"against the same metrics, but the members disagree for recording site '{site}':\n"
            f"{member_lines}\n"
            "Label the same covariate stores in Label Stores and select the same transient trace for every "
            "member, or remove the mismatched run from the group's member selection."
        )


def _write_group_tonic_tables(
    *, tonic_sites: dict[str, list[tuple[GroupMember, str]]], group_folder: str, output_root_folder: str
) -> None:
    """Write each recording site's per-member tonic means and their across-member summary.

    Parameters
    ----------
    tonic_sites : dict of str to list of (GroupMember, str)
        Members holding tonic means for each group recording site, with their run site name.
    group_folder : str
        Group output directory.
    output_root_folder : str
        Folder member labels are relative to.
    """
    for site, holders in tonic_sites.items():
        member_tables = {
            member.label(root=output_root_folder): read_tonic_from_hdf5(member.run_folder, run_site)
            for member, run_site in holders
        }
        write_group_table(
            filepath=group_folder, table=stack_member_tables(member_tables=member_tables), name="group_tonic_" + site
        )
        write_group_table(
            filepath=group_folder,
            table=summarize_member_tables(member_tables=member_tables, value_columns=["mean_zscore", "mean_dff"]),
            name="group_tonic_summary_" + site,
        )


def _write_group_covariate_correlation_tables(
    *, covariate_sites: dict[str, list[tuple[GroupMember, str]]], group_folder: str, output_root_folder: str
) -> None:
    """Write each recording site's per-member covariate correlations and their across-member summary.

    Parameters
    ----------
    covariate_sites : dict of str to list of (GroupMember, str)
        Members holding covariate correlations for each group recording site, with their run
        site name.
    group_folder : str
        Group output directory.
    output_root_folder : str
        Folder member labels are relative to.
    """
    for site, holders in covariate_sites.items():
        member_tables = {
            member.label(root=output_root_folder): read_covariate_correlations_from_hdf5(
                filepath=member.run_folder, recording_site=run_site
            ).set_index(["metric", "covariate"])
            for member, run_site in holders
        }
        write_group_table(
            filepath=group_folder,
            table=stack_member_tables(member_tables=member_tables),
            name="group_covariate_correlations_" + site,
        )
        write_group_table(
            filepath=group_folder,
            table=summarize_member_tables(member_tables=member_tables, value_columns=["pearson_r", "spearman_rho"]),
            name="group_covariate_correlations_summary_" + site,
        )


def _merge_group_stores_list(*, members: list[GroupMember]) -> np.ndarray:
    """Return the union of every member's storesList as a single store array.

    A member's control and signal labels take the group names of the recording sites it
    covers, and those of sites it does not cover are left out.

    Parameters
    ----------
    members : list of GroupMember
        The group's members.

    Returns
    -------
    np.ndarray
        2-D array with rows [store_id, store_label], deduplicated column-wise.
    """
    store_columns = []
    for member in members:
        group_sites = _member_run_sites(member=member)
        for store_id, label in read_stores_list(run_folder=member.run_folder).T:
            prefix = next((prefix for prefix in (CONTROL_PREFIX, SIGNAL_PREFIX) if label.startswith(prefix)), None)
            if prefix is None:
                store_columns.append((store_id, label))
            elif label[len(prefix) :] in group_sites:
                store_columns.append((store_id, prefix + group_sites[label[len(prefix) :]]))
    return np.unique(np.asarray(store_columns, dtype=str).T.reshape(2, -1), axis=1)


def _group_event_labels(*, store_array: np.ndarray, inputParameters: dict[str, object]) -> list[str]:
    """Return the event labels group averaging computes a PSTH average for.

    Parameters
    ----------
    store_array : np.ndarray
        Merged store array of every member run in the group.
    inputParameters : dict
        Full pipeline input parameters.

    Returns
    -------
    list of str
        Store labels with the continuously sampled streams dropped.
    """
    return [
        label
        for label in event_labels_for_analysis(store_array=store_array, inputParameters=inputParameters)
        if not is_continuous_label(label)
    ]


def _clear_group_results(*, group_folder: str) -> None:
    """Delete a group's previously averaged results, keeping its definition.

    A group is fully recomputed from its members each run, so stale results are removed
    first: otherwise dropping a member would leave that member's columns behind in files
    the new run does not rewrite. ``group_members.json`` is preserved — it is the
    definition the averaging is driven from, not a result.

    Parameters
    ----------
    group_folder : str
        Group output directory to clear.
    """
    for path in Path(group_folder).iterdir():
        if path.name == GROUP_MEMBERS_FILENAME:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def _filter_stores_list_to_averaged_events(*, store_array: np.ndarray, averaged_events: list[str]) -> np.ndarray:
    """Return the store array reduced to the group's continuous streams and averaged events.

    The group's ``storesList.csv`` is what Step 5 enumerates its plots from, so it must
    list only the events the group actually holds a PSTH for.

    Parameters
    ----------
    store_array : np.ndarray
        Merged store array of every member run in the group.
    averaged_events : list of str
        Event labels a PSTH average was written for.

    Returns
    -------
    np.ndarray
        2-D array with rows [store_id, store_label].
    """
    keep = [
        index
        for index in range(store_array.shape[1])
        if is_continuous_label(store_array[1, index]) or store_array[1, index] in averaged_events
    ]
    return store_array[:, keep]


def average_one_group(*, group_folder: str, inputParameters: dict[str, object]) -> None:
    """Average a single group's members into its directory.

    Parameters
    ----------
    group_folder : str
        Group output directory holding a ``group_members.json`` manifest.
    inputParameters : dict
        Full pipeline input parameters.

    Raises
    ------
    ValueError
        When the group holds no manifest, its members are unusable, a member's recording
        sites are ambiguous, only some members recording a site hold a tonic or
        covariate-correlation result for it, or those results are not comparable across members.
    """
    members = read_group_members(group_folder=group_folder)
    validate_group_member_run_folders(member_run_folders=group_member_run_folders(members=members))
    _validate_group_member_recording_sites(members=members)
    tonic_sites = _member_sites_with_results(members=members, prefix="tonic_")
    _validate_tonic_epochs_consistent_for_group(tonic_sites=tonic_sites)
    covariate_sites = _member_sites_with_results(members=members, prefix="covariate_correlations_")
    _validate_covariate_correlations_consistent_for_group(covariate_sites=covariate_sites)

    group_name = parse_group_name(group_folder)
    logger.info("Averaging %s member(s) into '%s'...", len(members), group_folder)

    _clear_group_results(group_folder=group_folder)
    write_analysis_parameters(
        destination=group_folder,
        analysis_parameters=build_analysis_parameters(inputParameters=inputParameters),
    )

    average_transients_for_group(members=members, group_folder=group_folder, inputParameters=inputParameters)
    progress.advance()

    output_root_folder = inputParameters["output_root_folder"]
    _write_group_tonic_tables(tonic_sites=tonic_sites, group_folder=group_folder, output_root_folder=output_root_folder)
    _write_group_covariate_correlation_tables(
        covariate_sites=covariate_sites, group_folder=group_folder, output_root_folder=output_root_folder
    )

    store_array = _merge_group_stores_list(members=members)
    averaged_events = []
    for event in _group_event_labels(store_array=store_array, inputParameters=inputParameters):
        if average_psth_for_group(
            members=members,
            event=event,
            group_folder=group_folder,
            inputParameters=inputParameters,
        ):
            averaged_events.append(event)
        progress.advance()

    write_stores_list(
        run_folder=group_folder,
        store_array=_filter_stores_list_to_averaged_events(store_array=store_array, averaged_events=averaged_events),
    )
    logger.info("Group '%s' averaged %s event(s) from %s member(s).", group_name, len(averaged_events), len(members))

    # After the filtered storesList.csv is written: comparison planning reads it to learn
    # which events the group actually holds averaged results for.
    execute_compute_psth_significance(group_folder, inputParameters)
    if inputParameters["computePsthSignificance"]:
        progress.advance()


def orchestrate_group_analysis(inputParameters: dict[str, object]) -> None:
    """Average every selected group's member runs into its own directory.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``selected_group_folders``.

    Raises
    ------
    ValueError
        When no groups are selected, or when a group's manifest or members are unusable.
    """
    group_folders = list(inputParameters["selected_group_folders"])
    validate_group_folders_selected(group_folders=group_folders)
    clear_step_completion(folders=group_folders, step="group_analysis")
    for group_folder in group_folders:
        average_one_group(group_folder=group_folder, inputParameters=inputParameters)
        record_step_completion(folders=[group_folder], step="group_analysis")


@step_error_handler
def run_group_analysis_step(input_parameters: dict[str, object]) -> None:
    """Run the Group Analysis step with progress reporting and failure handling attached.

    Parameters
    ----------
    input_parameters : dict
        Full pipeline input parameters.
    """
    group_folders = list(input_parameters["selected_group_folders"])
    validate_group_folders_selected(group_folders=group_folders)

    # One unit per event store per group, plus one per group for its transient average.
    total = 0
    for group_folder in group_folders:
        members = read_group_members(group_folder=group_folder)
        validate_group_member_run_folders(member_run_folders=group_member_run_folders(members=members))
        store_array = _merge_group_stores_list(members=members)
        total += len(_group_event_labels(store_array=store_array, inputParameters=input_parameters)) + 1
        if input_parameters["computePsthSignificance"]:
            total += 1
    progress.start(total)

    orchestrate_group_analysis(input_parameters)
