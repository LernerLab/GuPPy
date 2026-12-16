"""The project session table: one row per session, with columns the user defines.

A project is a pair of root folders: the input root that holds the session folders and the
output root that GuPPy writes into. The session table is a CSV in the output root with one row
per session folder of the project. Its ``session`` column names each session by its
path below the input root; every other column is the user's, holding facts such as the subject,
its sex, or the condition a session was recorded under.

The CSV is the source of truth. GuPPy adds a row for each session folder selected for the project
and removes a row only when the user deletes it, so the file can be edited in a spreadsheet
program, in the app, or through this module, and the edits are kept.
"""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .utils import session_relative_path

SESSION_TABLE_FILENAME = "guppy_session_table.csv"

# The one column GuPPy manages. Every other column belongs to the user.
SESSION_COLUMN = "session"
# Groups can be made by each session's selected run names, offered beside the table's columns under this name,
# so no column of the table may take it.
RUN_NAME_COLUMN = "run name"
# Each session's recording sites, read from its selected runs' store labels, are shown beside the table under
# this name, so no column of the table may take it either.
RECORDING_SITES_COLUMN = "recording sites"

# The unit of analysis that averages nothing beyond a session's own trials.
SESSION_UNIT = "Session"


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
    for reserved in (RUN_NAME_COLUMN, RECORDING_SITES_COLUMN):
        if reserved in columns:
            raise ValueError(
                f"The session table {source} has a {reserved!r} column, a name GuPPy keeps for a column it fills "
                "in itself. Rename the column."
            )
    if any(not str(column).strip() for column in columns):
        raise ValueError(f"The session table {source} has a column with no name. Name every column.")
    sessions = table[SESSION_COLUMN]
    if (sessions == "").any():
        raise ValueError(f"The session table {source} has a row with an empty {SESSION_COLUMN!r} value.")
    duplicated = sorted(set(sessions[sessions.duplicated()]))
    if duplicated:
        raise ValueError(
            f"The session table {source} lists these sessions more than once: {duplicated}. "
            f"Keep one row per session."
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
        If the table has no ``session`` column, an unnamed column, an empty ``session`` value, or a
        session listed twice.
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
        If ``table`` has no ``session`` column, an unnamed column, an empty ``session`` value, or a
        session listed twice.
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
