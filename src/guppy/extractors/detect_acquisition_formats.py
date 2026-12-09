import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.utils import is_group_folder, is_run_folder

logger = logging.getLogger(__name__)

# The file types _detect looks for. Matching on the suffix alone, without opening the files,
# keeps a scan of a whole lab tree fast and lets an unrelated CSV through rather than failing on it.
_ACQUISITION_FILE_SUFFIXES = (".nwb", ".tsq", ".doric", ".ppd", ".csv")


def _classify_csv_file(path: str | Path) -> str:
    """
    Classify a single CSV file as belonging to one of three modalities.

    Parameters
    ----------
    path : str or Path
        Absolute path to a CSV file.

    Returns
    -------
    str
        One of ``"doric"``, ``"npm"``, or ``"csv"``.
    """
    df = pd.read_csv(path, header=None, nrows=2, index_col=False, dtype=str)
    df = df.dropna(axis=1, how="all")
    header_values = np.array(df).flatten()
    non_numeric = [value for value in header_values if not _is_float(value)]

    # Doric CSV files have a 2-line all-string header (metadata + units rows) with no
    # numeric values in the first two rows at all.
    if len(non_numeric) == len(header_values):
        return "doric"

    # File has string headers (or numeric-only headers) — inspect column names to distinguish npm from csv.
    df = pd.read_csv(path, index_col=False)
    column_names = list(df.columns)

    # Doric v2 files store numeric values as column headers; treat them as headerless.
    if all(_is_float(name) for name in column_names):
        df = pd.read_csv(path, header=None)
        columns = np.array(list(df.columns), dtype=str)
    else:
        columns = np.array(column_names, dtype=str)

    if len(columns) == 1:
        if columns[0].lower() != "timestamps":
            message = (
                f"CSV file '{path}' has 1 column named '{columns[0]}', but the only-supported "
                "single-column CSV format requires the column to be named 'timestamps' (case-insensitive)."
            )
            logger.error(message)
            raise ValueError(message)
        return "csv"
    elif len(columns) == 3:
        required_columns = np.array(["timestamps", "data", "sampling_rate"])
        lowercase_columns = np.char.lower(columns)
        if (np.sort(required_columns) == np.sort(lowercase_columns)).all():
            return "csv"
        message = (
            f"CSV file '{path}' has columns {list(columns)}, but the 3-column CSV format "
            "requires column names 'timestamps', 'data', 'sampling_rate' (case-insensitive)."
        )
        logger.error(message)
        raise ValueError(message)
    elif len(columns) >= 2:
        return "npm"
    else:
        message = (
            f"CSV file '{path}' has {len(columns)} columns, which is not a recognized layout. "
            "Expected 1 column ('timestamps'), 2 columns (NPM event/data), or 3 columns "
            "('timestamps', 'data', 'sampling_rate')."
        )
        logger.error(message)
        raise ValueError(message)


def _is_float(value: object) -> bool:
    """Return True if *value* can be interpreted as a float."""
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _is_event_csv(path: str | Path) -> bool:
    """
    Return True if the CSV file is an event_csv: a single column named 'timestamps'.

    Parameters
    ----------
    path : str or Path
        Absolute path to a CSV file.

    Returns
    -------
    bool
    """
    df = pd.read_csv(path, nrows=0, index_col=False)
    columns = list(df.columns)
    return len(columns) == 1 and columns[0].lower() == "timestamps"


def _detect(folder_path: str) -> tuple[set[str], bool]:
    """Classify a session folder once, returning its trace formats and whether it holds event CSVs.

    Each CSV is opened and read a single time here, which is why both public detectors share it.
    """
    formats = set()

    # NWB .nwb files provide photometry channels via acquisition series
    session_folder = Path(folder_path)
    if any(session_folder.glob("*.nwb")):
        formats.add("nwb")

    # TDT .tsq files provide both photometry stores and TTL event stores
    if any(session_folder.glob("*.tsq")):
        formats.add("tdt")

    # Doric .doric files provide both photometry channels and digital TTL channels
    if any(session_folder.glob("*.doric")):
        formats.add("doric")

    # pyPhotometry .ppd files provide both photometry traces and digital TTL lines
    if any(session_folder.glob("*.ppd")):
        formats.add("pyphotometry")

    csv_paths = list(session_folder.glob("*.csv"))
    event_csv_by_path = {csv_path: _is_event_csv(csv_path) for csv_path in csv_paths}

    # Multi-column CSV files can be NPM, Doric CSV exports, or 3-column data_csv files.
    # NPM demultiplexes its raw files in memory and never writes intermediates to the
    # folder, so each modality is detected independently of the others here.
    non_event_csv_paths = [csv_path for csv_path, is_event in event_csv_by_path.items() if not is_event]
    if non_event_csv_paths:
        labels = {_classify_csv_file(csv_path) for csv_path in non_event_csv_paths}
        if "npm" in labels:
            formats.add("npm")
        if "doric" in labels:
            formats.add("doric")
        if "csv" in labels:
            formats.add("csv")

    return formats, any(event_csv_by_path.values())


def detect_trace_formats(folder_path: str) -> set[str]:
    """
    Detect the acquisition formats supplying photometry traces in a session folder.

    Unlike :func:`detect_acquisition_formats`, a single-column ``timestamps`` CSV does not
    make the folder a ``"csv"`` source here: such a file carries event onsets and no
    photometry channel.

    Parameters
    ----------
    folder_path : str
        Path to the session folder.

    Returns
    -------
    set of str
        Format strings for the trace sources found in the folder.
        Possible elements: ``"nwb"``, ``"tdt"``, ``"doric"``, ``"csv"``, ``"npm"``, ``"pyphotometry"``.
    """
    trace_formats, _has_event_csv = _detect(folder_path)
    return trace_formats


def detect_acquisition_formats(folder_path: str) -> set[str]:
    """
    Detect all acquisition formats present in a session folder.

    Returns every format that can supply data — photometry channels, TTL/event
    timestamps, or both.

    Parameters
    ----------
    folder_path : str
        Path to the session folder.

    Returns
    -------
    set of str
        Format strings for all sources found in the folder.
        Possible elements: ``"nwb"``, ``"tdt"``, ``"doric"``, ``"csv"``, ``"npm"``, ``"pyphotometry"``.
    """
    formats, has_event_csv = _detect(folder_path)

    # Single-column timestamp CSVs are genuine external TTL files read by
    # CsvRecordingExtractor. NpmRecordingExtractor owns its own event streams in
    # memory, so single-column files no longer originate from NPM processing.
    if has_event_csv:
        formats.add("csv")

    return formats


def find_session_folders(*, folder_path: str) -> list[str]:
    """
    Find the session folders anywhere below a folder.

    A session folder is one that directly holds an acquisition file (``.nwb``, ``.tsq``,
    ``.doric``, ``.ppd``, or ``.csv``) and has no session folder below it, so a subject folder
    holding a stray CSV beside its sessions is not one. Run folders, group folders, and hidden
    folders are not searched, and ``folder_path`` itself is never returned.

    Parameters
    ----------
    folder_path : str
        Folder to search below.

    Returns
    -------
    list of str
        Paths of the session folders found, sorted.
    """
    candidates = []
    for directory, subdirectory_names, file_names in os.walk(folder_path):
        subdirectory_names[:] = [
            name
            for name in subdirectory_names
            if not name.startswith(".") and not is_run_folder(name) and not is_group_folder(name)
        ]
        if directory == folder_path:
            continue
        if any(Path(name).suffix.lower() in _ACQUISITION_FILE_SUFFIXES for name in file_names):
            candidates.append(directory)
    folders_holding_a_candidate = {parent for candidate in candidates for parent in Path(candidate).parents}
    return sorted(candidate for candidate in candidates if Path(candidate) not in folders_holding_a_candidate)
