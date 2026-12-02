import fnmatch
import logging
import re
from pathlib import Path

import numpy as np

from ..utils._hdf5_io import read_hdf5, write_hdf5  # noqa: F401  (re-exported)
from ..utils.stores_list import (
    COMBINED_STORES_LIST_FILENAME,
    read_stores_list,
    write_stores_list,
)
from ..utils.utils import GroupMember

logger = logging.getLogger(__name__)

SIGNAL_PREFIX = "signal_"
CONTROL_PREFIX = "control_"
COVARIATE_PREFIX = "covariate_"
ZSCORE_PREFIX = "z_score_"
DFF_PREFIX = "dff_"

PSTH_SIGNIFICANCE_DIRNAME = "psth_significance_output"
PSTH_SIGNIFICANCE_PREFIX = "significance_"


def is_channel_label(label: str) -> bool:
    """
    Return True if a store label names a photometry channel.

    ``control`` and ``signal`` are matched as substrings, so a label containing
    either word anywhere is treated as a channel.

    Parameters
    ----------
    label : str
        Store label from row 1 of ``storesList.csv``.

    Returns
    -------
    bool
        True for control and signal channels.
    """
    lowered = label.lower()
    return "control" in lowered or "signal" in lowered


def is_covariate_label(label: str) -> bool:
    """
    Return True if a store label names a behavioral covariate.

    Parameters
    ----------
    label : str
        Store label from row 1 of ``storesList.csv``.

    Returns
    -------
    bool
        True for labels carrying the ``covariate_`` prefix.
    """
    return label.lower().startswith(COVARIATE_PREFIX)


def is_continuous_label(label: str) -> bool:
    """
    Return True if a store label names a continuously sampled stream.

    Photometry channels and behavioral covariates both carry a value per timestamp;
    event stores carry timestamps alone. Analyses that align to events — PSTH
    computation, artifact-window elimination, the visualization event list — use this
    to skip the streams they cannot align to.

    Parameters
    ----------
    label : str
        Store label from row 1 of ``storesList.csv``.

    Returns
    -------
    bool
        True for photometry channels and behavioral covariates.
    """
    return is_channel_label(label) or is_covariate_label(label)


def recording_site_from_channel_label(label: str) -> str:
    """
    Return the recording-site name of a control or signal channel label.

    The role is encoded as a fixed leading prefix (``signal_`` / ``control_``), so the
    recording site is recovered by stripping that prefix rather than by splitting on the
    last underscore. This keeps recording-site names that themselves contain underscores
    intact.

    Parameters
    ----------
    label : str
        Channel label, e.g. ``"signal_DMS"`` or ``"control_left_hemisphere"``.

    Returns
    -------
    str
        The recording-site name with its original case preserved, e.g. ``"DMS"`` or
        ``"left_hemisphere"``. Labels without a control/signal prefix are returned
        unchanged.
    """
    lowered = label.lower()
    if lowered.startswith(SIGNAL_PREFIX):
        return label[len(SIGNAL_PREFIX) :]
    if lowered.startswith(CONTROL_PREFIX):
        return label[len(CONTROL_PREFIX) :]
    return label


def recording_site_from_preprocessed_label(label: str) -> str:
    """
    Return the recording-site name of a ``z_score_*`` / ``dff_*`` label or basename.

    The prefix is stripped rather than split on the last underscore, so recording-site
    names containing underscores are preserved.

    Parameters
    ----------
    label : str
        Label or extension-stripped basename, e.g. ``"z_score_left_hemisphere"``.

    Returns
    -------
    str
        The recording-site name, e.g. ``"left_hemisphere"``.
    """
    if label.startswith(ZSCORE_PREFIX):
        return label[len(ZSCORE_PREFIX) :]
    if label.startswith(DFF_PREFIX):
        return label[len(DFF_PREFIX) :]
    return label


def member_preprocessed_basenames(*, member: GroupMember, metric_selection: str) -> dict[str, str]:
    """Return the preprocessed basenames a group member contributes, keyed by their group basename.

    Parameters
    ----------
    member : GroupMember
        A group's member.
    metric_selection : str
        ``"z_score"``, ``"dff"``, or any other value for both.

    Returns
    -------
    dict of str to str
        Run basename (e.g. ``"z_score_DMS_A"``) keyed by the basename the group writes it under
        (e.g. ``"z_score_DMS"``), for the recording sites the member covers.
    """
    if metric_selection == "z_score":
        prefixes = [ZSCORE_PREFIX]
    elif metric_selection == "dff":
        prefixes = [DFF_PREFIX]
    else:
        prefixes = [ZSCORE_PREFIX, DFF_PREFIX]
    run_basenames = sorted(
        {path.name.split(".")[0] for prefix in prefixes for path in Path(member.run_folder).glob(prefix + "*")}
    )
    run_sites = [recording_site_from_preprocessed_label(basename) for basename in run_basenames]
    group_sites = member.group_sites(run_sites)
    return {
        metric_from_preprocessed_label(basename) + "_" + group_sites[site]: basename
        for basename, site in zip(run_basenames, run_sites, strict=True)
        if site in group_sites
    }


def metric_from_preprocessed_label(label: str) -> str:
    """
    Return the metric name of a ``z_score_*`` / ``dff_*`` label or basename.

    Parameters
    ----------
    label : str
        Label or extension-stripped basename, e.g. ``"z_score_left_hemisphere"``.

    Returns
    -------
    str
        ``"z_score"`` or ``"dff"``.

    Raises
    ------
    ValueError
        If the label carries neither prefix.
    """
    if label.startswith(ZSCORE_PREFIX):
        return ZSCORE_PREFIX.rstrip("_")
    if label.startswith(DFF_PREFIX):
        return DFF_PREFIX.rstrip("_")

    message = f"Preprocessed label {label!r} starts with neither {ZSCORE_PREFIX!r} nor {DFF_PREFIX!r}."
    logger.error(message)
    raise ValueError(message)


def recording_site_from_channel_path(path: str) -> str:
    """
    Return the recording-site name of a ``control_*`` / ``signal_*`` HDF5 file path.

    Parameters
    ----------
    path : str or Path
        File path such as ``".../signal_left_hemisphere.hdf5"``.

    Returns
    -------
    str
        The recording-site name, e.g. ``"left_hemisphere"``.
    """
    return recording_site_from_channel_label(Path(path).stem)


def find_files(path: str | Path, glob_path: str, ignore_case: bool = False) -> list[Path]:
    """
    List files in ``path`` matching a glob pattern, optionally case-insensitively.

    Parameters
    ----------
    path : str or Path
        Directory to search.
    glob_path : str
        Glob-style pattern (e.g. ``'control_*'``).
    ignore_case : bool, optional
        When True, match the pattern case-insensitively. Default is False.

    Returns
    -------
    list of Path
        Absolute paths of matching files.
    """
    rule = (
        re.compile(fnmatch.translate(glob_path), re.IGNORECASE)
        if ignore_case
        else re.compile(fnmatch.translate(glob_path))
    )

    directory = Path(path).expanduser()
    return [entry for entry in directory.iterdir() if rule.match(entry.name)]


def check_TDT(filepath: str) -> bool:
    """
    Return True if ``filepath`` contains TDT ``.tsq`` files.

    Parameters
    ----------
    filepath : str or Path
        Directory to check.

    Returns
    -------
    bool
        True if at least one ``.tsq`` file exists in the directory.
    """
    return any(Path(filepath).glob("*.tsq"))


def decide_naming_convention(filepath: str) -> np.ndarray:
    """
    Find and pair control/signal HDF5 files in ``filepath``.

    Parameters
    ----------
    filepath : str
        Session output directory containing ``control_*`` and ``signal_*`` files.

    Returns
    -------
    path : np.ndarray
        Shape ``(2, N)`` array where row 0 contains control file paths and
        row 1 contains the matching signal file paths.
    """
    control_paths = find_files(filepath, "control_*", ignore_case=True)
    signal_paths = find_files(filepath, "signal_*", ignore_case=True)

    # Pair by recording-site name (fixed-prefix strip) rather than by sort position so
    # that recording-site names containing underscores are handled correctly.
    control_by_recording_site = {recording_site_from_channel_label(p.stem): p for p in control_paths}
    signal_by_recording_site = {recording_site_from_channel_label(p.stem): p for p in signal_paths}

    if set(control_by_recording_site) != set(signal_by_recording_site):
        control_without_signal = sorted(set(control_by_recording_site) - set(signal_by_recording_site))
        signal_without_control = sorted(set(signal_by_recording_site) - set(control_by_recording_site))
        parts = []
        if control_without_signal:
            parts.append(f"control file(s) without a matching signal: {', '.join(control_without_signal)}")
        if signal_without_control:
            parts.append(f"signal file(s) without a matching control: {', '.join(signal_without_control)}")
        message = (
            f"Mismatched control/signal files in '{filepath}' — "
            + "; ".join(parts)
            + ". Each signal must be paired with a control; re-run step 1 to fix the entries."
        )
        logger.error(message)
        raise ValueError(message)

    recording_sites = sorted(control_by_recording_site, key=str.casefold)
    path = np.asarray(
        [
            [control_by_recording_site[recording_site] for recording_site in recording_sites],
            [signal_by_recording_site[recording_site] for recording_site in recording_sites],
        ]
    )

    return path


def fetchCoords(filepath: str, naming: str, data: np.ndarray) -> np.ndarray:
    """
    Load artifact-removal boundary coordinates for a channel pair.

    Parameters
    ----------
    filepath : str
        Session output directory to search for the coordinates ``.npy`` file.
    naming : str
        Channel pair suffix used to build the filename.
    data : np.ndarray
        Timestamp array; its last element is used as a fallback end coordinate.

    Returns
    -------
    coords : np.ndarray
        Shape ``(N, 2)`` array of ``[start, end]`` bounds for good chunks.
    """

    coords_path = Path(filepath) / ("coordsForPreProcessing_" + naming + ".npy")

    if not coords_path.exists():
        coords = np.array([0, data[-1]])
    else:
        coords = np.load(coords_path)[:, 0]

    if coords.shape[0] % 2 != 0:
        message = (
            f"Coordinates file '{coords_path}' contains {coords.shape[0]} values, but artifact-removal "
            "coordinates must come in pairs (start, end) — i.e. an even count."
        )
        logger.error(message)
        raise ValueError(message)

    coords = coords.reshape(-1, 2)

    return coords


def get_coords(
    filepath: str, name: str, tsNew: np.ndarray, removeArtifacts: bool
) -> np.ndarray:  # TODO: Make less redundant with fetchCoords
    """
    Return artifact-removal boundary coordinates, or a single full-span window.

    Parameters
    ----------
    filepath : str
        Session output directory.
    name : str
        Channel pair suffix used to locate the coordinates file.
    tsNew : np.ndarray
        Corrected timestamp array; defines the full-span fallback window.
    removeArtifacts : bool
        When True, load saved coordinates; when False, return a single window
        spanning the full recording.

    Returns
    -------
    coords : np.ndarray
        Shape ``(N, 2)`` array of ``[start, end]`` bounds for good chunks.
    """
    if removeArtifacts == True:
        coords = fetchCoords(filepath, name, tsNew)
    else:
        dt = tsNew[1] - tsNew[0]
        coords = np.array([[tsNew[0] - dt, tsNew[-1] + dt]])
    return coords


def check_storeslistfile(run_folders: list[str]) -> np.ndarray:
    """
    Merge the storesList CSVs of several run folders.

    Parameters
    ----------
    run_folders : list of str
        Run directories holding a ``storesList.csv``.

    Returns
    -------
    store_array : np.ndarray
        2-D array with rows [store_id, store_label] merged across all run folders.
    """
    store_array = np.array([[], []])
    for run_folder in run_folders:
        store_array = np.concatenate(
            (
                store_array,
                read_stores_list(run_folder=run_folder),
            ),
            axis=1,
        )

    store_array = np.unique(store_array, axis=1)

    return store_array


def write_combined_stores_list(run_folders: list[object], store_array: np.ndarray) -> None:
    """
    Write a combined storesList CSV to each output directory.

    Parameters
    ----------
    run_folders : list
        Sequence of ``[filepath, ...]`` entries; ``filepath`` is the output directory.
    store_array : np.ndarray
        2-D store array with rows [store_id, store_label].
    """
    for k in range(len(run_folders)):
        filepath = run_folders[k][0]
        write_stores_list(run_folder=filepath, store_array=store_array, filename=COMBINED_STORES_LIST_FILENAME)


def get_control_and_signal_channel_names(store_array: np.ndarray) -> np.ndarray:
    """
    Extract and pair control/signal display names from a store_array array.

    Parameters
    ----------
    store_array : np.ndarray
        2-D array with rows [store_id, store_label].

    Returns
    -------
    control_signal_names : np.ndarray
        Shape ``(2, N)`` array where row 0 is control display names and
        row 1 is the matching signal display names.
    """
    store_labels = store_array[1, :]

    # Group control and signal labels by their recording-site name (fixed-prefix strip)
    # so pairing is explicit rather than dependent on sort order. This keeps
    # recording-site names that contain underscores intact.
    control_by_recording_site = {}
    signal_by_recording_site = {}
    for label in store_labels:
        lowered = label.lower()
        if lowered.startswith(CONTROL_PREFIX):
            control_by_recording_site[recording_site_from_channel_label(label)] = label
        elif lowered.startswith(SIGNAL_PREFIX):
            signal_by_recording_site[recording_site_from_channel_label(label)] = label

    signal_without_control = sorted(set(signal_by_recording_site) - set(control_by_recording_site), key=str.casefold)
    control_without_signal = sorted(set(control_by_recording_site) - set(signal_by_recording_site), key=str.casefold)
    if signal_without_control or control_without_signal:
        parts = []
        if signal_without_control:
            parts.append(f"signal recording site(s) without a matching control: {', '.join(signal_without_control)}")
        if control_without_signal:
            parts.append(f"control recording site(s) without a matching signal: {', '.join(control_without_signal)}")
        message = (
            "Mismatched signal/control recording-site pairs in storesList — "
            + "; ".join(parts)
            + ". Every 'signal_<recording_site>' must have a matching 'control_<recording_site>'. "
            "Re-run step 1 (Label Stores) to fix the recording-site names."
        )
        logger.error(message)
        raise ValueError(message)

    recording_sites = sorted(control_by_recording_site, key=str.casefold)
    control_signal_names = np.asarray(
        [
            [control_by_recording_site[recording_site] for recording_site in recording_sites],
            [signal_by_recording_site[recording_site] for recording_site in recording_sites],
        ]
    )

    return control_signal_names


def make_dir_for_cross_correlation(filepath: str) -> str:
    """
    Create and return the cross-correlation output subdirectory.

    Parameters
    ----------
    filepath : str or Path
        Parent directory inside which ``cross_correlation_output/`` is created.

    Returns
    -------
    run_folder : Path
        Path to the cross-correlation output directory.
    """
    run_folder = Path(filepath) / "cross_correlation_output"
    run_folder.mkdir(exist_ok=True)
    return run_folder


def recording_sites_for_output_directory(filepath: str) -> list[str]:
    """
    Return the recording-site names an output directory holds results for.

    Read from ``storesList.csv`` rather than from the preprocessed trace filenames, so a
    directory that holds averaged results but no traces of its own (a group) needs no
    stand-in files to name its sites.

    Parameters
    ----------
    filepath : str
        Path to an output directory: a session run folder or a group folder.

    Returns
    -------
    list of str
        Recording-site names, in the order their channels appear in ``storesList.csv``.
    """
    store_array = read_stores_list(run_folder=filepath)
    sites = []
    for label in store_array[1, :]:
        if not is_channel_label(label):
            continue
        site = recording_site_from_channel_label(label)
        if site not in sites:
            sites.append(site)
    return sites


def make_dir_for_psth_significance(filepath: str) -> str:
    """
    Create and return the PSTH significance output subdirectory.

    Parameters
    ----------
    filepath : str or Path
        Parent directory inside which ``psth_significance_output/`` is created.

    Returns
    -------
    run_folder : Path
        Path to the PSTH significance output directory.
    """
    run_folder = Path(filepath) / PSTH_SIGNIFICANCE_DIRNAME
    # Created rather than checked-then-created: comparisons run in parallel, so two
    # workers can otherwise both find it missing and race to make it.
    run_folder.mkdir(parents=True, exist_ok=True)
    return run_folder
