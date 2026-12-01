"""The project session table: one row per session, with columns the user defines.

A project is a pair of root folders: the input root that holds the session folders and the
output root that GuPPy writes into. The session table is a CSV in the output root with one row
per session folder of the project. Its ``session`` column names each session by its
path below the input root; every other column is the user's, holding facts such as the subject,
its sex, or the condition a session was recorded under.

The CSV is the source of truth. GuPPy adds a row for each session folder selected for the project
and never removes one, so the file can be edited in a spreadsheet program, in the app, or through this module, and
the edits are kept.

A session folder that holds several animals recorded together gets one row per animal. Each of
those rows names the animal's recording sites in the ``recording_sites`` column, so the user's
columns, such as the subject, describe one animal.
"""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .utils import GroupMember, session_relative_path

SESSION_TABLE_FILENAME = "guppy_session_table.csv"

# The one column GuPPy manages. Every other column belongs to the user.
SESSION_COLUMN = "session"

# Optional column naming the recording sites a row covers, for sessions holding several animals.
# Written "DMS_A=DMS; NAc_A=NAc": each run site, and the name it takes in groups when renamed.
RECORDING_SITES_COLUMN = "recording_sites"


def parse_recording_sites(*, value: str) -> dict[str, str] | None:
    """Parse a ``recording_sites`` cell into the recording sites a row covers.

    Parameters
    ----------
    value : str
        The cell, such as ``"DMS_A=DMS; NAc_A=NAc"``. Entries are separated by ``;``. An entry
        ``DMS_A=DMS`` covers run site ``DMS_A`` and names it ``DMS`` in groups; an entry ``DMS_A``
        keeps the site's name.

    Returns
    -------
    dict of str to str or None
        Group site name keyed by run site name, in the cell's order; ``None`` for an empty cell,
        which covers every recording site of the session.

    Raises
    ------
    ValueError
        If an entry or either side of an ``=`` is empty, an entry holds more than one ``=``, or a
        run site or group name is listed twice.
    """
    if not value.strip():
        return None
    recording_sites = {}
    for entry in value.split(";"):
        parts = [part.strip() for part in entry.split("=")]
        if len(parts) > 2 or not all(parts):
            raise ValueError(
                f"The {RECORDING_SITES_COLUMN!r} value {value!r} has an unreadable entry {entry.strip()!r}. Write "
                "each recording site as 'site' or 'site=name in groups', separated by ';', e.g. 'DMS_A=DMS; NAc_A=NAc'."
            )
        run_site, group_site = parts[0], parts[-1]
        if run_site in recording_sites:
            raise ValueError(f"The {RECORDING_SITES_COLUMN!r} value {value!r} lists recording site {run_site!r} twice.")
        recording_sites[run_site] = group_site
    if len(set(recording_sites.values())) < len(recording_sites):
        raise ValueError(
            f"The {RECORDING_SITES_COLUMN!r} value {value!r} gives two recording sites the same name. Each site of "
            "one animal needs its own name in groups."
        )
    return recording_sites


def session_table_path(*, output_root_folder: str) -> str:
    """Return where a project's session table is stored.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    str
        ``<output root>/guppy_session_table.csv``.
    """
    return str(Path(output_root_folder) / SESSION_TABLE_FILENAME)


def session_key(*, session_path: str, input_root_folder: str) -> str:
    """Return the ``session`` value that names a session folder in the session table.

    Parameters
    ----------
    session_path : str
        Path to a session folder.
    input_root_folder : str
        The project's input root folder.

    Returns
    -------
    str
        The session folder's path below ``input_root_folder``, written with forward slashes.

    Raises
    ------
    ValueError
        If ``session_path`` does not sit below ``input_root_folder``.
    """
    return Path(session_relative_path(session_path=session_path, input_root_folder=input_root_folder)).as_posix()


def session_folder(*, session: str, input_root_folder: str) -> str:
    """Return the session folder a ``session`` value names.

    Parameters
    ----------
    session : str
        A value of the session table's ``session`` column.
    input_root_folder : str
        The project's input root folder.

    Returns
    -------
    str
        Absolute path of the session folder.
    """
    return str(Path(input_root_folder) / Path(session))


def _validate_session_table(*, table: pd.DataFrame, source: str) -> None:
    columns = list(table.columns)
    if SESSION_COLUMN not in columns:
        raise ValueError(
            f"The session table {source} has no {SESSION_COLUMN!r} column; its columns are {columns}. "
            f"Add a {SESSION_COLUMN!r} column naming each session folder by its path below the input root folder."
        )
    if any(not str(column).strip() for column in columns):
        raise ValueError(f"The session table {source} has a column with no name. Name every column.")
    sessions = table[SESSION_COLUMN]
    if (sessions == "").any():
        raise ValueError(f"The session table {source} has a row with an empty {SESSION_COLUMN!r} value.")
    duplicated = sorted(set(sessions[sessions.duplicated()]))
    if duplicated and RECORDING_SITES_COLUMN not in columns:
        raise ValueError(
            f"The session table {source} lists these sessions more than once: {duplicated}. Keep one row per "
            f"session, or, for a session holding several animals, add a {RECORDING_SITES_COLUMN!r} column naming "
            "each row's recording sites."
        )
    if RECORDING_SITES_COLUMN in columns:
        for session, rows in table.groupby(SESSION_COLUMN, sort=True):
            row_sites = [parse_recording_sites(value=value) for value in rows[RECORDING_SITES_COLUMN]]
            if len(rows) == 1:
                continue
            if any(sites is None for sites in row_sites):
                raise ValueError(
                    f"The session table {source} has {len(rows)} rows for session {session!r}, but not every one "
                    f"names its {RECORDING_SITES_COLUMN!r}. Give each animal's row the recording sites it covers."
                )
            listed = [site for sites in row_sites for site in sites]
            shared = sorted({site for site in listed if listed.count(site) > 1})
            if shared:
                raise ValueError(
                    f"The session table {source} gives recording sites {shared} of session {session!r} to more "
                    "than one row. Each recording site belongs to one animal's row."
                )


def read_session_table(*, output_root_folder: str) -> pd.DataFrame:
    """Read a project's session table.

    Every cell is read as a string exactly as written, so an empty cell is ``""`` and values such
    as ``"NA"`` or ``"007"`` come back unchanged. Converting a column to numbers is up to the caller.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    pandas.DataFrame
        One row per session, in file order. The ``session`` column comes first, followed by the
        user's columns in file order.

    Raises
    ------
    FileNotFoundError
        If the project has no session table yet; :func:`update_session_table` creates it.
    ValueError
        If the table has no ``session`` column, an unnamed column, or an empty ``session`` value, or
        lists a session twice other than as rows naming disjoint ``recording_sites``.
    """
    path = session_table_path(output_root_folder=output_root_folder)
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    _validate_session_table(table=table, source=repr(path))
    user_columns = [column for column in table.columns if column != SESSION_COLUMN]
    return table[[SESSION_COLUMN, *user_columns]].reset_index(drop=True)


def write_session_table(*, output_root_folder: str, table: pd.DataFrame) -> None:
    """Write a project's session table, replacing the one on disk.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.
    table : pandas.DataFrame
        The whole table, with a ``session`` column and any user columns. Values are written as
        strings; a missing value is written as an empty cell.

    Raises
    ------
    ValueError
        If ``table`` has no ``session`` column, an unnamed column, or an empty ``session`` value, or
        lists a session twice other than as rows naming disjoint ``recording_sites``.
    """
    as_text = table.fillna("").astype(str)
    _validate_session_table(table=as_text, source="being saved")
    user_columns = [column for column in as_text.columns if column != SESSION_COLUMN]
    path = session_table_path(output_root_folder=output_root_folder)
    as_text[[SESSION_COLUMN, *user_columns]].to_csv(path, index=False)


def add_sessions(*, table: pd.DataFrame, sessions: Sequence[str]) -> pd.DataFrame:
    """Return a session table with a row appended for each session it does not list yet.

    Parameters
    ----------
    table : pandas.DataFrame
        A session table.
    sessions : sequence of str
        ``session`` values, as returned by :func:`session_key`.

    Returns
    -------
    pandas.DataFrame
        ``table`` with the new sessions appended in sorted order, their user columns empty. Rows
        already in ``table`` keep their order and values.
    """
    listed = set(table[SESSION_COLUMN])
    new_sessions = sorted(set(sessions) - listed)
    new_rows = pd.DataFrame({column: [""] * len(new_sessions) for column in table.columns})
    new_rows[SESSION_COLUMN] = new_sessions
    return pd.concat([table, new_rows], ignore_index=True)


def split_rows(*, table: pd.DataFrame, rows: Sequence[int]) -> pd.DataFrame:
    """Return a session table with a copy of each given row inserted below it.

    Used when a session holds several animals: each animal gets its own row, and the
    ``recording_sites`` column, added empty if the table lacks it, says which sites each covers.

    Parameters
    ----------
    table : pandas.DataFrame
        A session table.
    rows : sequence of int
        Positions of the rows to copy.

    Returns
    -------
    pandas.DataFrame
        ``table`` with one more row for each of ``rows``, carrying the same values.
    """
    table = table.reset_index(drop=True)
    if RECORDING_SITES_COLUMN not in table.columns:
        table = table.assign(**{RECORDING_SITES_COLUMN: ""})
    positions = sorted([*range(len(table)), *rows])
    return table.iloc[positions].reset_index(drop=True)


def group_members_for_run_folders(*, run_folders: Sequence[str], output_root_folder: str) -> list[GroupMember]:
    """Return the group members a selection of run folders stands for.

    A run folder of a session listed on several rows of the session table, one per animal,
    stands for one member per row, covering that row's ``recording_sites``. Every other run
    folder is one member covering all of its recording sites.

    Parameters
    ----------
    run_folders : sequence of str
        Run folders selected as a group's members.
    output_root_folder : str
        The project's output root folder, which holds the session table and mirrors each
        session's path below the input root.

    Returns
    -------
    list of GroupMember
        The members, in the order of ``run_folders`` and then of the table's rows.
    """
    if not Path(session_table_path(output_root_folder=output_root_folder)).exists():
        return [GroupMember(run_folder=run_folder) for run_folder in run_folders]
    table = read_session_table(output_root_folder=output_root_folder)
    rows_by_session = {}
    if RECORDING_SITES_COLUMN in table.columns:
        for session, value in zip(table[SESSION_COLUMN], table[RECORDING_SITES_COLUMN], strict=True):
            rows_by_session.setdefault(session, []).append(parse_recording_sites(value=value))

    output_root = Path(output_root_folder).resolve()
    members = []
    for run_folder in run_folders:
        session_directory = Path(run_folder).resolve().parent
        session = (
            session_directory.relative_to(output_root).as_posix() if output_root in session_directory.parents else ""
        )
        row_sites = rows_by_session.get(session, [None])
        members.extend(GroupMember(run_folder=run_folder, recording_sites=sites) for sites in row_sites)
    return members


def update_session_table(
    *, input_root_folder: str, output_root_folder: str, session_folders: Sequence[str]
) -> pd.DataFrame:
    """Create or extend a project's session table with the given session folders.

    The table is created with a single ``session`` column when the project has none. Each
    session folder the table does not list yet gets a new row. Rows are never removed, so a
    session left out of ``session_folders``, or whose folder has moved or been deleted, keeps its
    row and everything entered in it.

    Parameters
    ----------
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder. Created if it does not exist.
    session_folders : sequence of str
        Paths to session folders below ``input_root_folder``.

    Returns
    -------
    pandas.DataFrame
        The table as written to disk.

    Raises
    ------
    ValueError
        If a session folder does not sit below ``input_root_folder``.
    """
    sessions = [
        session_key(session_path=session_path, input_root_folder=input_root_folder) for session_path in session_folders
    ]
    Path(output_root_folder).mkdir(parents=True, exist_ok=True)
    if Path(session_table_path(output_root_folder=output_root_folder)).exists():
        table = read_session_table(output_root_folder=output_root_folder)
    else:
        table = pd.DataFrame({SESSION_COLUMN: pd.Series([], dtype=str)})
    table = add_sessions(table=table, sessions=sessions)
    write_session_table(output_root_folder=output_root_folder, table=table)
    return table
