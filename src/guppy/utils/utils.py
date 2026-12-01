import json
import logging
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

RAISE_ISSUE_URL = "https://github.com/LernerLab/GuPPy/issues/new"

_RUN_FOLDER_PREFIX = "output_"
_RUN_NAME_MARKER = "_" + _RUN_FOLDER_PREFIX
_FORBIDDEN_RUN_NAME_CHARACTERS = ("/", "\\", ":", "\0")

# Group output directories are named "<group_name>_group". The marker contains no
# "_output_", so discover_run_folders can never return a group folder.
_GROUP_NAME_MARKER = "_group"

# Records which run folders a group averaged, so the group can be reopened and rebuilt
# and so column N of a group PSTH can be traced back to member N.
GROUP_MEMBERS_FILENAME = "group_members.json"

# NPM decomposition parameters chosen interactively in Step 1 are not part of the
# saved analysis parameters, so they are persisted next to storesList.csv for Step 2.
NPM_PARAMS_FILENAME = ".npm_params.json"
NPM_PARAM_KEYS = ("npm_split_events", "npm_time_unit", "npm_timestamp_column_name", "noChannels")

# Event-label prefix for the transient trains that stand in for external TTLs when
# useTransientsAsEvents is on. Prepended to a preprocessed basename it yields the
# event file name, e.g. "transients_" + "z_score_DMS" -> transients_z_score_DMS.hdf5.
TRANSIENT_EVENT_PREFIX = "transients_"


def write_npm_params(*, run_folder: str, npm_params: dict[str, object]) -> None:
    """Persist the NPM decomposition parameters for one output directory.

    The NPM choices made during Step 1 (event splitting, the session's timestamp
    unit and timestamp column) determine how :class:`NpmRecordingExtractor`
    demultiplexes the raw files in memory. They are written next to
    ``storesList.csv`` so Step 2 can reproduce the identical decomposition.

    Parameters
    ----------
    run_folder : str
        Output directory where ``storesList.csv`` is written.
    npm_params : dict
        The NPM parameters (keys in :data:`NPM_PARAM_KEYS`) to persist.
    """
    with (Path(run_folder) / NPM_PARAMS_FILENAME).open("w") as file:
        json.dump(npm_params, file, indent=4)


def load_npm_params(run_folder: str) -> dict[str, object]:
    """Load persisted NPM decomposition parameters from an output directory.

    Parameters
    ----------
    run_folder : str
        Output directory possibly containing the NPM parameters file.

    Returns
    -------
    dict
        The persisted NPM parameters, or an empty dict if none were written.

    Raises
    ------
    ValueError
        If the file predates the session-wide timestamp unit and so records no
        unit that can be trusted to match the one its data was read with.
    """
    npm_params_path = Path(run_folder) / NPM_PARAMS_FILENAME
    if not npm_params_path.exists():
        return {}
    with npm_params_path.open() as file:
        npm_params = json.load(file)

    if "npm_time_unit" not in npm_params:
        message = (
            f"'{npm_params_path}' records no 'npm_time_unit' and was written by a GuPPy version whose "
            "recorded timestamp unit did not always match the one applied. Re-run Step 1 (Label Stores) "
            f"for '{run_folder}' to record the unit this session's timestamps are in."
        )
        logger.error(message)
        raise ValueError(message)

    return npm_params


@dataclass(frozen=True)
class GroupMember:
    """One recording a group averages: a whole run folder, or some of its recording sites.

    A session folder can hold several animals recorded together. Each animal then joins a
    group as its own member covering only its recording sites, and those sites take the names
    the group uses for them, so ``DMS_A`` from a two-animal session averages with the ``DMS``
    of single-animal sessions.

    Parameters
    ----------
    run_folder : str
        Absolute path of the member's run folder.
    recording_sites : dict of str to str, optional
        The run's recording sites this member covers, each mapped to the name the group gives
        it. ``None`` covers every recording site of the run under its own name.
    """

    run_folder: str
    recording_sites: dict[str, str] | None = None

    def group_sites(self, run_sites: Iterable[str]) -> dict[str, str]:
        """Return the group name of each of ``run_sites`` this member covers.

        Parameters
        ----------
        run_sites : iterable of str
            Recording sites present in the member's run folder.

        Returns
        -------
        dict of str to str
            Group site name keyed by run site name, for the covered sites only.
        """
        if self.recording_sites is None:
            return {site: site for site in run_sites}
        return {site: self.recording_sites[site] for site in run_sites if site in self.recording_sites}

    def label(self, *, root: str) -> str:
        """Return the member's column label in the group's result files.

        Parameters
        ----------
        root : str
            Folder the run folder's label is relative to, normally the output root folder.

        Returns
        -------
        str
            The run folder's path below ``root``, followed by the covered run sites in
            parentheses when the member covers only some of them.
        """
        run_label = output_label_under(path=self.run_folder, root=root)
        if self.recording_sites is None:
            return run_label
        return f"{run_label} ({', '.join(self.recording_sites)})"


def write_group_members(*, group_folder: str, members: Sequence[GroupMember]) -> None:
    """Persist the members a group is averaged from.

    A member covering every recording site of its run is written as the run folder's path;
    one covering some of them as ``{"run_folder": ..., "recording_sites": {...}}``.

    Parameters
    ----------
    group_folder : str
        Group output directory receiving the manifest.
    members : sequence of GroupMember
        The group's members, in averaging order.
    """
    entries = [
        (
            member.run_folder
            if member.recording_sites is None
            else {"run_folder": member.run_folder, "recording_sites": dict(member.recording_sites)}
        )
        for member in members
    ]
    with (Path(group_folder) / GROUP_MEMBERS_FILENAME).open("w") as file:
        json.dump({"member_run_folders": entries}, file, indent=4)


def read_group_members(*, group_folder: str) -> list[GroupMember]:
    """Return the members recorded in a group's manifest.

    Parameters
    ----------
    group_folder : str
        Group output directory holding the manifest.

    Returns
    -------
    list of GroupMember
        The group's members, in averaging order.

    Raises
    ------
    ValueError
        If the group directory holds no manifest.
    """
    manifest_path = Path(group_folder) / GROUP_MEMBERS_FILENAME
    if not manifest_path.exists():
        message = (
            f"{group_folder!r} holds no {GROUP_MEMBERS_FILENAME}, so it was not created by GuPPy's "
            "Group Analysis step. Re-create the group from the Group Analysis card."
        )
        logger.error(message)
        raise ValueError(message)
    with manifest_path.open() as file:
        entries = json.load(file)["member_run_folders"]
    return [
        (
            GroupMember(run_folder=entry)
            if isinstance(entry, str)
            else GroupMember(run_folder=entry["run_folder"], recording_sites=entry["recording_sites"])
        )
        for entry in entries
    ]


def group_member_run_folders(*, members: Sequence[GroupMember]) -> list[str]:
    """Return the distinct run folders of a group's members, in first-seen order.

    Parameters
    ----------
    members : sequence of GroupMember
        A group's members.

    Returns
    -------
    list of str
        Run folders, each listed once even when several members share it.
    """
    return list(dict.fromkeys(member.run_folder for member in members))


def takeOnlyDirs(paths: list[str]) -> list[str]:
    """Filter a list of paths to include only directories.

    Parameters
    ----------
    paths : list of str
        Mixed list of file and directory paths.

    Returns
    -------
    list of str
        Subset of ``paths`` containing only directories.
    """
    return [path for path in paths if not Path(path).is_file()]


def is_run_folder(path: str) -> bool:
    """Return whether a directory's name is that of an output directory.

    Recognizes both the ``output_<run name>`` directories written under an output base
    directory and the ``<session basename>_output_<run name>`` directories of the
    inside-the-session layout.

    Parameters
    ----------
    path : str
        Path to check.

    Returns
    -------
    bool
        ``True`` when the basename carries the run-folder marker.
    """
    return _RUN_FOLDER_PREFIX in Path(str(path).rstrip("/\\")).name


def parse_run_name(run_folder: str) -> str:
    """Return the run name of an output directory.

    Reads everything after the last ``output_`` in the basename, which covers the
    ``output_<run name>`` directories written under an output root folder and the
    ``<session basename>_output_<run name>`` directories of the inside-the-session
    layout.

    Parameters
    ----------
    run_folder : str
        Path to an output directory.

    Returns
    -------
    str
        The run name.

    Raises
    ------
    ValueError
        If the basename does not match the expected pattern.
    """
    # Strip both separators so trailing forward slashes are tolerated on Windows
    # (where os.sep is "\\" but paths can still use "/").
    basename = Path(str(run_folder).rstrip("/\\")).name
    index = basename.rfind(_RUN_FOLDER_PREFIX)
    if index < 0:
        raise ValueError(
            f"Cannot parse run name from {run_folder!r}: basename {basename!r} does not match "
            f"'output_<run_name>' or '<session_basename>_output_<run_name>' pattern."
        )
    return basename[index + len(_RUN_FOLDER_PREFIX) :]


def parse_session_basename(run_folder: str) -> str:
    """Return the name of the session folder an output directory belongs to.

    An output directory always sits in a directory named for its session: the mirror
    of the session under the output root folder, or the session folder itself in
    the inside-the-session layout.

    Parameters
    ----------
    run_folder : str
        Path to an output directory.

    Returns
    -------
    str
        The session folder's basename.
    """
    return Path(_normalize(run_folder)).parent.name


def _normalize(path: str) -> str:
    """Return ``path`` as an absolute, symlink-resolved path.

    Session folders reach GuPPy from a file browser and input root folders can be typed, so the
    two sides of a containment check are resolved before they are compared.
    """
    return str(Path(str(path).rstrip("/\\")).resolve())


def session_is_under_input_root(*, session_path: str, input_root_folder: str | None) -> bool:
    """Return whether a session folder sits inside the input root folder.

    Parameters
    ----------
    session_path : str
        Path to a session folder.
    input_root_folder : str or None
        Directory the session folders are selected inside.

    Returns
    -------
    bool
        ``True`` when the session sits strictly below ``input_root_folder``.
    """
    if input_root_folder is None:
        return False
    return Path(_normalize(input_root_folder)) in Path(_normalize(session_path)).parents


def session_relative_path(*, session_path: str, input_root_folder: str | None) -> str:
    """Return a session folder's path relative to the input root folder it was selected under.

    Parameters
    ----------
    session_path : str
        Path to a session folder.
    input_root_folder : str or None
        Directory the session folders are selected inside.

    Returns
    -------
    str
        ``session_path`` relative to ``input_root_folder``.

    Raises
    ------
    ValueError
        If ``input_root_folder`` is ``None`` or ``session_path`` does not sit under it.
    """
    if input_root_folder is None:
        raise ValueError(
            f"No input root folder given for session {str(session_path)!r}, so its path cannot be mirrored "
            f"into the output root folder. Pick an input root folder in the Input Folder Selection card."
        )
    session = Path(_normalize(session_path))
    root = Path(_normalize(input_root_folder))
    if session == root or root not in session.parents:
        raise ValueError(
            f"Session folder {str(session)!r} is not inside the input root folder {str(root)!r}, so its "
            f"output directory has no place in the mirrored output tree."
        )
    return str(session.relative_to(root))


def run_folder_label(run_folder: str) -> str:
    """Return a label naming both the session and the run an output directory holds.

    Group results carry one column per member run, so the label has to stay distinct
    across sessions even though the directories themselves are named for the run alone.

    Parameters
    ----------
    run_folder : str
        Path to an output directory.

    Returns
    -------
    str
        ``<session basename>_output_<run name>``.
    """
    return parse_session_basename(run_folder) + _RUN_NAME_MARKER + parse_run_name(run_folder)


def relative_output_labels(paths: Sequence[str]) -> dict[str, str]:
    """Label each output directory by its path below what the whole set has in common.

    Run folders are named for the run alone, so a basename does not identify a run
    among several sessions'. The label is the real path below the deepest directory
    the given set shares, which grows only as far as it has to: runs of one session
    are told apart by ``output_1`` alone, runs of different sessions carry the
    session, and sessions sharing a folder name carry their parents too.

    Parameters
    ----------
    paths : sequence of str
        Paths to run folders and group folders.

    Returns
    -------
    dict of {str: str}
        Each path mapped to its label, written with forward slashes.
    """
    root = common_parent_directory(paths=[_normalize(path) for path in paths])
    return {str(path): Path(_normalize(path)).relative_to(root).as_posix() for path in paths}


def output_label_under(*, path: str, root: str) -> str:
    """Label one output directory by its path below ``root``.

    Unlike :func:`relative_output_labels` this does not depend on what else is
    selected, so it suits a label that is written to disk and read back later.

    Parameters
    ----------
    path : str
        Path to a run folder or a group folder.
    root : str
        Folder the label is relative to, normally the output root folder.

    Returns
    -------
    str
        ``path`` below ``root``, written with forward slashes, or the folder's own
        name when it does not sit under ``root``.
    """
    directory = Path(_normalize(path))
    root_directory = Path(_normalize(root))
    if root_directory not in directory.parents:
        # Group folders are written to a destination of their own, which is not
        # required to sit under the output directory.
        return directory.name
    return directory.relative_to(root_directory).as_posix()


def run_directory_root(*, session_path: str, output_root_folder: str, input_root_folder: str) -> str:
    """Return the folder a session's run folders are written into.

    The session's path relative to ``input_root_folder`` is mirrored under
    ``output_root_folder``, so ``<input root>/subject1/session1`` writes its runs into
    ``<output root>/subject1/session1``. Pointing both roots at the same folder is what
    puts the runs inside the session folder itself.

    Parameters
    ----------
    session_path : str
        Path to a session folder.
    output_root_folder : str
        Folder the mirrored output tree is written into.
    input_root_folder : str
        Folder the session folders are selected inside.

    Returns
    -------
    str
        The folder that holds this session's run folders.
    """
    relative = session_relative_path(session_path=session_path, input_root_folder=input_root_folder)
    return str(Path(output_root_folder) / relative)


def discover_run_folders(session_path: str, *, output_root_folder: str, input_root_folder: str) -> list[str]:
    """Return all run folders belonging to a session, sorted by run name.

    Both shapes are recognized: the ``output_<run name>`` folders GuPPy writes, and the
    ``<session>_output_<run name>`` folders written before version 2.0.0-beta4, so an
    analysis made by an earlier version still opens. Only the first shape is ever
    created; see :func:`legacy_run_folders`.

    Parameters
    ----------
    session_path : str
        Path to a session folder.
    output_root_folder : str
        Folder the mirrored output tree is written into.
    input_root_folder : str
        Folder the session folders are selected inside.

    Returns
    -------
    list of str
        Absolute paths of the session's run folders, sorted deterministically: numeric
        run names first (sorted numerically), then non-numeric run names (sorted
        case-insensitively).
    """
    root = run_directory_root(
        session_path=session_path, output_root_folder=output_root_folder, input_root_folder=input_root_folder
    )
    candidates = {
        str(path)
        for pattern in (_RUN_FOLDER_PREFIX + "*", "*" + _RUN_NAME_MARKER + "*")
        for path in Path(root).glob(pattern)
        if path.is_dir()
    }
    return sorted(candidates, key=_run_name_sort_key_for_path)


def legacy_run_folders(run_folders: Sequence[str]) -> list[str]:
    """Return the run folders among ``run_folders`` carrying the pre-2.0.0-beta4 name.

    Reading these is deprecated: they still open, but every run GuPPy creates is named
    ``output_<run name>``, so the old shape can only leave a dataset, never enter one.

    Parameters
    ----------
    run_folders : sequence of str
        Paths to run folders.

    Returns
    -------
    list of str
        Those whose basename is ``<session>_output_<run name>`` rather than
        ``output_<run name>``.
    """
    return [
        str(run_folder)
        for run_folder in run_folders
        if not Path(_normalize(run_folder)).name.startswith(_RUN_FOLDER_PREFIX)
    ]


def sibling_run_folders(run_folder: str) -> list[str]:
    """Return every output directory written beside ``run_folder`` for the same session.

    Parameters
    ----------
    run_folder : str
        Path to an output directory.

    Returns
    -------
    list of str
        Absolute paths of the session's output directories, ``run_folder``
        included, sorted by run name.
    """
    root = str(Path(_normalize(run_folder)).parent)
    candidates = [str(path) for path in Path(root).glob("*" + _RUN_FOLDER_PREFIX + "*") if path.is_dir()]
    return sorted(candidates, key=_run_name_sort_key_for_path)


def run_folder_for_run(session_path: str, run_name: str, *, output_root_folder: str, input_root_folder: str) -> str:
    """Build the path of the run folder for a given run name.

    Does not check whether the folder exists.

    Parameters
    ----------
    session_path : str
        Path to a session folder.
    run_name : str
        Run name the folder is for.
    output_root_folder : str
        Folder the mirrored output tree is written into.
    input_root_folder : str
        Folder the session folders are selected inside.

    Returns
    -------
    str
        Path of the run folder, named ``output_<run name>``.
    """
    root = run_directory_root(
        session_path=session_path, output_root_folder=output_root_folder, input_root_folder=input_root_folder
    )
    return str(Path(root) / (_RUN_FOLDER_PREFIX + run_name))


def selected_session_runs(*, inputParameters: dict[str, object]) -> list[tuple[str, str]]:
    """Flatten ``selected_runs`` into ``(session_path, run_name)`` pairs.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters.

    Returns
    -------
    list of (str, str)
        One pair per selected run, in the order the sessions and runs were selected.
    """
    selected_runs: dict[str, list[str]] = inputParameters["selected_runs"]
    return [(session_path, run_name) for session_path, run_names in selected_runs.items() for run_name in run_names]


def selected_run_folders(*, inputParameters: dict[str, object]) -> list[str]:
    """Return every selected run folder across the selected sessions.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``session_folders`` and what
        :func:`select_run_folders` reads.

    Returns
    -------
    list of str
        Absolute paths of the selected run folders, session by session.
    """
    return [
        run_folder
        for session_path in inputParameters["session_folders"]
        for run_folder in select_run_folders(session_path, inputParameters=inputParameters)
    ]


def select_run_folders(session_path: str, *, inputParameters: dict[str, object]) -> list[str]:
    """Return the output directories the run selection names for one session.

    Parameters
    ----------
    session_path : str
        Path to a session folder.
    inputParameters : dict
        Full pipeline input parameters; supplies ``selected_runs`` (the run names
        to keep, per session) and ``output_root_folder`` / ``input_root_folder`` (where
        the session's output directories live).

    Returns
    -------
    list of str
        Absolute paths of the selected output directories.

    Raises
    ------
    ValueError
        When the session has no selected run names, when a requested run name has
        no matching directory, or when a selected directory is missing
        ``storesList.csv``. The error message lists the available run names so
        the user can correct their input.
    """
    output_root_folder = inputParameters.get("output_root_folder")
    input_root_folder = inputParameters.get("input_root_folder")
    selected_runs = (inputParameters.get("selected_runs") or {}).get(session_path)
    if not selected_runs:
        raise ValueError(
            f"select_run_folders requires an explicit non-empty list of run names for session "
            f"{session_path!r}; got {selected_runs!r}. Pick at least one existing run "
            "directory in the Output Folder Selection panel."
        )
    available = discover_run_folders(
        session_path, output_root_folder=output_root_folder, input_root_folder=input_root_folder
    )
    available_by_name = {parse_run_name(directory): directory for directory in available}
    missing = [run for run in selected_runs if run not in available_by_name]
    if missing:
        raise ValueError(
            f"Output directory not found in {session_path!r} for run name(s) {missing!r}. "
            f"Available runs: {sorted(available_by_name.keys())!r}. "
            "Either run step 1 with the requested run name first, or update the selected_runs filter."
        )

    selected = [available_by_name[run] for run in selected_runs]
    missing_stores = [run_folder for run_folder in selected if not (Path(run_folder) / "storesList.csv").exists()]
    if missing_stores:
        raise ValueError(
            f"Selected output directories are missing storesList.csv: {missing_stores!r}. "
            "Re-run step 1 (Label Stores) for these run names before continuing."
        )
    return sorted(selected, key=_run_name_sort_key_for_path)


def validate_run_name(run_name: str) -> None:
    """Validate that ``run_name`` is a legal run-name suffix.

    Rejects empty strings, whitespace-only strings, path separators, ``..``,
    null bytes, and any string that contains the literal substring
    ``_output_`` (which would break round-tripping through
    :func:`parse_run_name`).

    Parameters
    ----------
    run_name : str
        Candidate run-name suffix.

    Raises
    ------
    ValueError
        If ``run_name`` is invalid.
    """
    if not isinstance(run_name, str):
        raise ValueError(f"run_name must be a string; got {type(run_name).__name__}.")
    if not run_name:
        raise ValueError("run_name must be a non-empty string.")
    if run_name.strip() != run_name or not run_name.strip():
        raise ValueError(f"run_name {run_name!r} must not contain leading/trailing whitespace or be all whitespace.")
    for character in _FORBIDDEN_RUN_NAME_CHARACTERS:
        if character in run_name:
            raise ValueError(
                f"run_name {run_name!r} contains forbidden character {character!r}. "
                f"Path separators and null bytes are not allowed."
            )
    if ".." in run_name:
        raise ValueError(f"run_name {run_name!r} must not contain '..' (path traversal).")
    if _RUN_NAME_MARKER in run_name:
        raise ValueError(
            f"run_name {run_name!r} must not contain the substring {_RUN_NAME_MARKER!r}; "
            "this would break parsing of the output directory name."
        )


def parse_group_name(group_folder: str) -> str:
    """Return the group name of a group output directory.

    Parameters
    ----------
    group_folder : str
        Path to a ``<group_name>_group`` directory.

    Returns
    -------
    str
        The group name.

    Raises
    ------
    ValueError
        If the basename does not match the expected pattern.
    """
    basename = Path(str(group_folder).rstrip("/\\")).name
    if not basename.endswith(_GROUP_NAME_MARKER) or basename == _GROUP_NAME_MARKER:
        raise ValueError(
            f"Cannot parse group name from {group_folder!r}: basename {basename!r} does not match "
            f"'<group_name>_group' pattern."
        )
    return basename[: -len(_GROUP_NAME_MARKER)]


def common_parent_directory(*, paths: Sequence[str]) -> str:
    """Return the deepest directory that contains every one of ``paths``.

    Parameters
    ----------
    paths : sequence of str
        Absolute paths to selected session folders.

    Returns
    -------
    str
        The parent directory shared by all ``paths`` when they sit side by side,
        or their nearest common ancestor when they do not.
    """
    parent_directories = {str(Path(path).parent) for path in paths}
    return os.path.commonpath(sorted(parent_directories))


def is_group_folder(path: str) -> bool:
    """Report whether a path names a group output directory.

    Parameters
    ----------
    path : str
        Path to test.

    Returns
    -------
    bool
        ``True`` when the basename ends with ``_group`` and is not itself a run
        folder (a run named ``group`` would otherwise match both).
    """
    basename = Path(str(path).rstrip("/\\")).name
    if is_run_folder(basename):
        return False
    return basename.endswith(_GROUP_NAME_MARKER) and basename != _GROUP_NAME_MARKER


def discover_group_folders(destination_directory: str) -> list[str]:
    """Return all group output directories within a destination directory.

    Parameters
    ----------
    destination_directory : str
        Directory that group output directories are written into.

    Returns
    -------
    list of str
        Absolute paths of every ``<group_name>_group`` subdirectory, sorted
        case-insensitively by group name.
    """
    candidates = [str(path) for path in Path(destination_directory).glob("*" + _GROUP_NAME_MARKER) if path.is_dir()]
    group_folders = [path for path in candidates if is_group_folder(path)]
    return sorted(group_folders, key=lambda path: parse_group_name(path).casefold())


def group_folder_for_group(*, destination_directory: str, group_name: str) -> str:
    """Build the path of the output directory for a given group name.

    Does not check whether the directory exists.

    Parameters
    ----------
    destination_directory : str
        Directory the group output directory is written into.
    group_name : str
        Name of the group.

    Returns
    -------
    str
        Path of the group output directory.
    """
    return str(Path(destination_directory) / (group_name + _GROUP_NAME_MARKER))


def validate_group_name(group_name: str) -> None:
    """Validate that ``group_name`` is a legal group name.

    Rejects empty strings, whitespace-only strings, path separators, ``..``,
    null bytes, and any string containing ``_output_`` or ``_group`` (either of
    which would make the resulting directory indistinguishable from a run
    folder or from a session folder that merely ends in ``_group``).

    Parameters
    ----------
    group_name : str
        Candidate group name.

    Raises
    ------
    ValueError
        If ``group_name`` is invalid.
    """
    if not isinstance(group_name, str):
        raise ValueError(f"group_name must be a string; got {type(group_name).__name__}.")
    if not group_name:
        raise ValueError("group_name must be a non-empty string. Type a name in the Group Analysis card.")
    if group_name.strip() != group_name or not group_name.strip():
        raise ValueError(
            f"group_name {group_name!r} must not contain leading/trailing whitespace or be all whitespace."
        )
    for character in _FORBIDDEN_RUN_NAME_CHARACTERS:
        if character in group_name:
            raise ValueError(
                f"group_name {group_name!r} contains forbidden character {character!r}. "
                f"Path separators and null bytes are not allowed."
            )
    if ".." in group_name:
        raise ValueError(f"group_name {group_name!r} must not contain '..' (path traversal).")
    for marker in (_RUN_NAME_MARKER, _GROUP_NAME_MARKER):
        if marker in group_name:
            raise ValueError(
                f"group_name {group_name!r} must not contain the substring {marker!r}; "
                "this would break parsing of the group directory name."
            )


def _run_name_sort_key(run_name: str) -> tuple[int, int, str]:
    """Sort key that orders numeric run names ahead of alphanumeric ones."""
    try:
        return (0, int(run_name), "")
    except ValueError:
        return (1, 0, run_name.casefold())


def _run_name_sort_key_for_path(path: str) -> tuple[int, int, str]:
    """Sort key that orders output-directory paths by their run-name suffix."""
    try:
        run_name = parse_run_name(path)
    except ValueError:
        return (2, 0, Path(path).name.casefold())
    return _run_name_sort_key(run_name)


def get_all_stores_for_combining_data(run_folders: list[str]) -> list[list[str]]:
    """Group output directories by run-name suffix for cross-session combining.

    Parameters
    ----------
    run_folders : list of str
        Paths to ``<basename>_output_<run_name>`` directories across all sessions.

    Returns
    -------
    list of list of str
        One inner list per distinct run name.  Inner lists are sorted
        case-insensitively by path; outer ordering puts numeric run names
        first (numerically) and then alphanumeric run names (case-insensitive).
    """
    run_name_to_paths = {}
    for path in run_folders:
        try:
            run_name = parse_run_name(path)
        except ValueError:
            continue
        run_name_to_paths.setdefault(run_name, []).append(path)

    ordered_run_names = sorted(run_name_to_paths.keys(), key=_run_name_sort_key)
    return [sorted(run_name_to_paths[name], key=str.casefold) for name in ordered_run_names]


def transient_event_labels(*, inputParameters: dict[str, object]) -> list[str]:
    """Return the event labels contributed by the detected transients.

    The labels are derived from the parameters rather than discovered on disk, so
    transient event files left behind by an earlier run cannot re-enter the analysis
    once the toggle is switched off.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters.

    Returns
    -------
    list of str
        ``[]`` when ``useTransientsAsEvents`` is off, otherwise one label per metric
        the transient detector runs on, e.g. ``["transients_z_score"]``.
    """
    if inputParameters["useTransientsAsEvents"] == False:
        return []

    selectForTransientsComputation = inputParameters["selectForTransientsComputation"]
    if selectForTransientsComputation == "z_score":
        metrics = ["z_score"]
    elif selectForTransientsComputation == "dff":
        metrics = ["dff"]
    else:
        metrics = ["z_score", "dff"]

    return [TRANSIENT_EVENT_PREFIX + metric for metric in metrics]


def event_labels_for_analysis(*, store_array: np.ndarray, inputParameters: dict[str, object]) -> list[str]:
    """Return every store label the PSTH and visualization steps should fan out over.

    Parameters
    ----------
    store_array : np.ndarray
        2-D array with rows [store_id, store_label].
    inputParameters : dict
        Full pipeline input parameters.

    Returns
    -------
    list of str
        The storesList labels, followed by the transient event labels when
        ``useTransientsAsEvents`` is on. Labels are deduplicated in first-seen order,
        since two stores may share a label across the merged storesList files.
    """
    labels = list(store_array[1, :]) + transient_event_labels(inputParameters=inputParameters)
    return list(dict.fromkeys(labels))


def read_Df(filepath: str, event: str, name: str) -> pd.DataFrame:
    """Read a PSTH HDF5 file and return it as a DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the session output directory.
    event : str
        Event name used in the filename.
    name : str
        z-score/dff basename; when non-empty the filename is
        ``<event>_<name>.h5``, otherwise ``<event>.h5``.

    Returns
    -------
    pandas.DataFrame
        PSTH data loaded from the HDF5 file.
    """
    event = event.replace("\\", "_")
    event = event.replace("/", "_")
    if name:
        hdf5_path = Path(filepath) / (event + f"_{name}.h5")
    else:
        hdf5_path = Path(filepath) / (event + ".h5")
    df = pd.read_hdf(hdf5_path, key="df", mode="r")

    return df


def resolve_run_folders(session_folders: list, inputParameters: dict) -> list[str]:
    """Return the output (run) folders a compute job wrote for the given sessions.

    Mirrors the folder selection the step workers use: per-session run folders normally,
    or the first folder of each combine-group when ``combine_data`` is set.

    Parameters
    ----------
    session_folders : list
        Session directories to resolve.
    inputParameters : dict
        Pipeline configuration; must include ``'combine_data'``, ``'selected_runs'``,
        ``'output_root_folder'`` and ``'input_root_folder'``.

    Returns
    -------
    list of str
        The resolved run folders.
    """
    run_folders: list[str] = []
    for session in session_folders:
        run_folders.append(select_run_folders(session, inputParameters=inputParameters))
    run_folders = list(np.concatenate(run_folders).flatten())

    if inputParameters["combine_data"] == True:
        return [group[0] for group in get_all_stores_for_combining_data(run_folders)]
    return run_folders
