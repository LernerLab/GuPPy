"""The project session table: one row per session, with columns the user defines.

A project is a pair of root folders: the input root that holds the session folders and the
output root that GuPPy writes into. The session table is a CSV in the output root with one row
per session folder found under the input root. Its ``session`` column names each session by its
path below the input root; every other column is the user's, holding facts such as the subject,
its sex, or the condition a session was recorded under.

The CSV is the source of truth. GuPPy adds a row for every session it finds and never removes
one, so the file can be edited in a spreadsheet program, in the app, or through this module, and
the edits are kept.
"""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .utils import is_group_folder, is_run_folder, session_relative_path
from ..extractors.detect_acquisition_formats import detect_acquisition_formats

SESSION_TABLE_FILENAME = "guppy_session_table.csv"

# The one column GuPPy manages. Every other column belongs to the user.
SESSION_COLUMN = "session"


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


def _contains_session(*, folder: Path, excluded_folders: set[Path], sessions: list[Path]) -> bool:
    # Depth first, so a folder is judged only after everything below it: a folder holding data is a
    # session only when no deeper folder is one. A subject folder that keeps a notes CSV beside its
    # session folders is therefore never read, and never taken for a session itself.
    found_below = False
    for child in sorted(folder.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child in excluded_folders:
            continue
        if is_run_folder(str(child)) or is_group_folder(str(child)):
            continue
        found_below = (
            _contains_session(folder=child, excluded_folders=excluded_folders, sessions=sessions) or found_below
        )
    if found_below:
        return True
    if detect_acquisition_formats(str(folder)):
        sessions.append(folder)
        return True
    return False


def discover_sessions(*, input_root_folder: str, output_root_folder: str) -> list[str]:
    """Find every session folder below a project's input root folder.

    A folder is a session when it holds acquisition data that GuPPy reads and no folder below it
    does. That covers subjects nested in folders of their own, sessions sitting directly in the
    input root, and folders that hold the sessions of several subjects, all in one tree. Hidden
    folders, run folders, group folders, and an output root folder nested inside the input root
    are not searched.

    Parameters
    ----------
    input_root_folder : str
        The project's input root folder. It is never a session itself.
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    list of str
        Absolute paths of the session folders, sorted.
    """
    input_root = Path(input_root_folder).resolve()
    output_root = Path(output_root_folder).resolve()
    excluded_folders = set() if output_root == input_root else {output_root}
    sessions = []
    for child in sorted(input_root.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child in excluded_folders:
            continue
        if is_run_folder(str(child)) or is_group_folder(str(child)):
            continue
        _contains_session(folder=child, excluded_folders=excluded_folders, sessions=sessions)
    return sorted(str(session) for session in sessions)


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


def update_session_table(*, input_root_folder: str, output_root_folder: str) -> pd.DataFrame:
    """Create or extend a project's session table from the sessions below its input root.

    The table is created with a single ``session`` column when the project has none. Each
    session found by :func:`discover_sessions` that the table does not list gets a new row.
    Rows are never removed, so a session folder that has moved or been deleted keeps its row
    and everything entered in it.

    Parameters
    ----------
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder. Created if it does not exist.

    Returns
    -------
    pandas.DataFrame
        The table as written to disk.
    """
    Path(output_root_folder).mkdir(parents=True, exist_ok=True)
    if Path(session_table_path(output_root_folder=output_root_folder)).exists():
        table = read_session_table(output_root_folder=output_root_folder)
    else:
        table = pd.DataFrame({SESSION_COLUMN: pd.Series([], dtype=str)})
    discovered = [
        session_key(session_path=session_path, input_root_folder=input_root_folder)
        for session_path in discover_sessions(
            input_root_folder=input_root_folder, output_root_folder=output_root_folder
        )
    ]
    table = add_sessions(table=table, sessions=discovered)
    write_session_table(output_root_folder=output_root_folder, table=table)
    return table
