import logging
from pathlib import Path

import numpy as np

from .io_utils import member_preprocessed_basenames
from .standard_io import (
    read_freq_and_amp_from_hdf5,
    write_freq_and_amp_to_csv,
    write_freq_and_amp_to_hdf5,
)
from ..utils.utils import GroupMember

logger = logging.getLogger(__name__)


def average_transients_for_group(
    *, members: list[GroupMember], group_folder: str, inputParameters: dict[str, object]
) -> None:
    """
    Combine transient frequency and amplitude results across a group's members.

    Parameters
    ----------
    members : list of GroupMember
        The group's members, whose run folders hold the precomputed ``freqAndAmp_*.h5`` files.
    group_folder : str
        Group output directory the combined results are written into.
    inputParameters : dict
        Analysis configuration dictionary; must include
        ``'selectForTransientsComputation'``.
    """

    logger.debug("Combining results for frequency and amplitude of transients in z-score data...")
    selectForTransientsComputation = inputParameters["selectForTransientsComputation"]

    # Every member's (label, run folder, run basename), bucketed by the basename the group writes.
    # The label is written to disk, so it is anchored to the output directory rather than to
    # whichever members happen to be selected.
    entries_by_group_basename = {}
    for member in members:
        member_label = member.label(root=inputParameters["output_root_folder"])
        basenames = member_preprocessed_basenames(member=member, metric_selection=selectForTransientsComputation)
        for group_basename, run_basename in basenames.items():
            entries_by_group_basename.setdefault(group_basename, []).append(
                (member_label, member.run_folder, run_basename)
            )

    for group_basename in sorted(entries_by_group_basename):
        freq_and_amp_values = []
        fileName = []
        for member_label, run_folder, run_basename in entries_by_group_basename[group_basename]:
            if not (Path(run_folder) / ("freqAndAmp_" + run_basename + ".h5")).exists():
                continue
            df = read_freq_and_amp_from_hdf5(run_folder, run_basename)
            freq_and_amp_values.append(np.array([df["freq (events/min)"].iloc[0], df["amplitude"].iloc[0]]))
            fileName.append(member_label)

        freq_and_amp_values = np.asarray(freq_and_amp_values)
        write_freq_and_amp_to_hdf5(
            group_folder,
            freq_and_amp_values,
            group_basename,
            index=fileName,
            columns=["freq (events/min)", "amplitude"],
        )
        write_freq_and_amp_to_csv(
            group_folder,
            freq_and_amp_values,
            "freqAndAmp_" + group_basename + ".csv",
            index=fileName,
            columns=["freq (events/min)", "amplitude"],
        )
    logger.info("Results for frequency and amplitude of transients in z-score data are combined.")
