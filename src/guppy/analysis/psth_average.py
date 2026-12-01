import logging
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .io_utils import (
    make_dir_for_cross_correlation,
    member_preprocessed_basenames,
    recording_site_from_preprocessed_label,
)
from .psth_utils import create_Df_for_psth, getCorrCombinations
from ..utils.utils import GroupMember, read_Df

logger = logging.getLogger(__name__)


def average_psth_for_group(
    *, members: list[GroupMember], event: str, group_folder: str, inputParameters: dict[str, object]
) -> bool:
    """
    Average PSTH, peak/AUC, and cross-correlation results across a group's members.

    Each member contributes the recording sites it covers, under the names the group gives
    them, and each group recording site is averaged over the members holding it.

    Parameters
    ----------
    members : list of GroupMember
        The group's members, whose run folders hold the precomputed PSTH files to average.
    event : str
        Event label to average across the members.
    group_folder : str
        Group output directory the averaged results are written into.
    inputParameters : dict
        Analysis configuration dictionary; must include ``'selectForComputePsth'``.

    Returns
    -------
    bool
        Whether a PSTH average was written for ``event``. False when no member
        holds a PSTH for it.
    """

    event = event.replace("\\", "_")
    event = event.replace("/", "_")

    logger.debug("Averaging group of data...")
    selectForComputePsth = inputParameters["selectForComputePsth"]
    # One column per member, and the columns are written to disk, so the label is anchored
    # to the output directory rather than to whichever members happen to be selected.
    member_labels = [member.label(root=inputParameters["output_root_folder"]) for member in members]

    # Every member's (label, run folder, run basename), bucketed by the basename the group writes.
    entries_by_group_basename = {}
    for member, member_label in zip(members, member_labels, strict=True):
        basenames = member_preprocessed_basenames(member=member, metric_selection=selectForComputePsth)
        for group_basename, run_basename in basenames.items():
            entries_by_group_basename.setdefault(group_basename, []).append(
                (member_label, member.run_folder, run_basename)
            )

    # read PSTH for each event and make the average of it. Save the final output to the group folder.
    wrote_psth = False
    for group_basename in sorted(entries_by_group_basename):
        group_event = event + "_" + recording_site_from_preprocessed_label(group_basename)
        psth, psth_bins = [], []
        columns = []
        bin_columns = []
        for member_label, run_folder, run_basename in entries_by_group_basename[group_basename]:
            run_event = event + "_" + recording_site_from_preprocessed_label(run_basename)
            psth_path = Path(run_folder) / (run_event + f"_{run_basename}.h5")
            if not psth_path.exists():
                continue
            df = read_Df(run_folder, run_event, run_basename)
            column_names = list(df.columns)
            regex = re.compile("bin_[(]")
            bin_columns = [column_names[i] for i in range(len(column_names)) if regex.match(column_names[i])]
            psth.append(np.asarray(df["mean"]))
            columns.append(member_label)
            if len(bin_columns) > 0:
                psth_bins.append(df[bin_columns])

        if len(psth) == 0:
            logger.warning(
                "No PSTH files found for event %r (basename %r, selectForComputePsth=%r) across the selected folders; "
                "skipping average for this event.",
                event,
                group_basename,
                selectForComputePsth,
            )
            continue

        if len(bin_columns) > 0:
            df_bins = pd.concat(psth_bins, axis=1)
            df_bins_mean = df_bins.T.groupby(df_bins.columns).mean().T
            df_bins_err = df_bins.T.groupby(df_bins.columns).std().T / math.sqrt(df_bins.shape[1])
            error_column_names = list(df_bins_err.columns)
            error_rename_map = {}
            for column_name in error_column_names:
                name_parts = column_name.split("_")
                error_rename_map[column_name] = f"{name_parts[0]}_err_{name_parts[1]}"
            df_bins_err = df_bins_err.rename(columns=error_rename_map)
            columns = columns + list(df_bins_mean.columns) + list(df_bins_err.columns)
            df_bins_mean_err = pd.concat([df_bins_mean, df_bins_err], axis=1).T
            psth, df_bins_mean_err = np.asarray(psth), np.asarray(df_bins_mean_err)
            psth = np.concatenate((psth, df_bins_mean_err), axis=0)
        else:
            psth = psth_shape_check(psth)
            psth = np.asarray(psth)

        timestamps = np.asarray(df["timestamps"]).reshape(1, -1)
        psth = np.concatenate((psth, timestamps), axis=0)
        columns = columns + ["timestamps"]
        create_Df_for_psth(group_folder, group_event, group_basename, psth, columns=columns)
        wrote_psth = True

    # read PSTH peak and area for each event and combine them. Save the final output to an average folder
    for group_basename in sorted(entries_by_group_basename):
        group_name = event + "_" + recording_site_from_preprocessed_label(group_basename) + "_" + group_basename
        peak_area_frames = []
        row_indices = []
        for _, run_folder, run_basename in entries_by_group_basename[group_basename]:
            run_name = event + "_" + recording_site_from_preprocessed_label(run_basename) + "_" + run_basename
            if not (Path(run_folder) / ("peak_AUC_" + run_name + ".h5")).exists():
                continue
            df = read_Df_area_peak(run_folder, run_name)
            peak_area_frames.append(df)
            row_indices.append(list(df.index))

        if len(peak_area_frames) == 0:
            logger.warning(
                "No peak/AUC files found for event %r (basename %r) across the selected folders; skipping peak/AUC "
                "average for this event.",
                event,
                group_basename,
            )
            continue
        row_indices = list(np.concatenate(row_indices))
        new_df = pd.concat(peak_area_frames, axis=0)
        new_df.to_csv(Path(group_folder) / f"peak_AUC_{group_name}.csv", index=row_indices)
        new_df.to_hdf(Path(group_folder) / f"peak_AUC_{group_name}.h5", key="df", mode="w", index=row_indices)

    # Each member's cross-correlations between two of its covered sites, bucketed by the name
    # the pair takes in the group.
    correlations_by_group_name = {}
    for member, member_label in zip(members, member_labels, strict=True):
        corr_info, session_types = getCorrCombinations(member.run_folder, inputParameters)
        group_sites = member.group_sites(corr_info)
        correlation_folder = Path(member.run_folder) / "cross_correlation_output"
        for correlation_type in session_types:
            for k in range(1, len(corr_info)):
                first_site, second_site = corr_info[k - 1], corr_info[k]
                if first_site not in group_sites or second_site not in group_sites:
                    continue
                run_name = correlation_type + "_" + first_site + "_" + second_site
                if not (correlation_folder / ("corr_" + event + "_" + run_name + ".h5")).exists():
                    continue
                group_name = correlation_type + "_" + group_sites[first_site] + "_" + group_sites[second_site]
                correlations_by_group_name.setdefault(group_name, []).append(
                    (member_label, read_Df(correlation_folder, "corr_" + event, run_name))
                )

    for group_name, correlations in sorted(correlations_by_group_name.items()):
        corr = np.array([df["mean"] for _, df in correlations])
        timestamps = np.array(correlations[-1][1]["timestamps"]).reshape(1, -1)
        corr = np.concatenate((corr, timestamps), axis=0)
        columns = [member_label for member_label, _ in correlations] + ["timestamps"]
        create_Df_for_psth(
            make_dir_for_cross_correlation(group_folder), "corr_" + event, group_name, corr, columns=columns
        )

    logger.info("Group of data averaged.")

    return wrote_psth


def psth_shape_check(psth: list[np.ndarray]) -> list[np.ndarray]:
    """
    Pad or truncate PSTH trial arrays so they all share the same length.

    Parameters
    ----------
    psth : list of np.ndarray
        List of 1-D PSTH mean arrays, potentially with differing lengths.

    Returns
    -------
    psth : list of np.ndarray
        List of arrays all truncated or NaN-padded to the length of the last element.
    """

    each_ln = []
    for i in range(len(psth)):
        each_ln.append(psth[i].shape[0])

    each_ln = np.asarray(each_ln)
    keep_ln = each_ln[-1]

    for i in range(len(psth)):
        if psth[i].shape[0] > keep_ln:
            psth[i] = psth[i][:keep_ln]
        elif psth[i].shape[0] < keep_ln:
            psth[i] = np.append(psth[i], np.full(keep_ln - len(psth[i]), np.nan))
        else:
            psth[i] = psth[i]

    return psth


def read_Df_area_peak(filepath: str, name: str) -> pd.DataFrame:
    """
    Read a peak/AUC HDF5 file and return its DataFrame.

    Parameters
    ----------
    filepath : str
        Directory containing the ``peak_AUC_<name>.h5`` file.
    name : str
        Filename stem (without the ``peak_AUC_`` prefix or ``.h5`` suffix).

    Returns
    -------
    df : pd.DataFrame
        DataFrame of peak and area-under-curve metrics.
    """
    output_path = Path(filepath) / ("peak_AUC_" + name + ".h5")
    df = pd.read_hdf(output_path, key="df", mode="r")

    return df
