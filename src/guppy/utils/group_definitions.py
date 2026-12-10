"""Groups defined by a column of the project's session table.

Choosing a "compare by" column splits the selected sessions by their value in that column: the
sessions sharing a value form one group, named after the value. Each group's members are the
selected runs of its sessions. The groups of one column are written side by side under
``<output root>/groups/<column>/<value>_group``, so groups made from different columns never
collide.
"""

from pathlib import Path

from .session_table import (
    SESSION_COLUMN,
    read_session_table,
    session_key,
    session_table_path,
)
from .utils import (
    discover_group_folders,
    group_folder_for_group,
    select_run_folders,
    validate_group_name,
)

GROUPS_FOLDER_NAME = "groups"


def compare_by_columns(*, output_root_folder: str) -> list[str]:
    """Return the session-table columns a group comparison can be made by.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    list of str
        The table's user columns in file order; empty when the project has no session table.
    """
    if not Path(session_table_path(output_root_folder=output_root_folder)).exists():
        return []
    table = read_session_table(output_root_folder=output_root_folder)
    return [column for column in table.columns if column != SESSION_COLUMN]


def compare_by_folder(*, output_root_folder: str, compare_by: str) -> str:
    """Return the directory the groups of one compare-by column are written into.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.
    compare_by : str
        Session-table column the groups are made by.

    Returns
    -------
    str
        ``<output root>/groups/<compare_by>``.
    """
    return str(Path(output_root_folder) / GROUPS_FOLDER_NAME / compare_by)


def session_values(
    *, session_folders: list[str], compare_by: str, input_root_folder: str, output_root_folder: str
) -> dict[str, str | None]:
    """Return each session's value in a session-table column.

    Parameters
    ----------
    session_folders : list of str
        Paths of the session folders to look up.
    compare_by : str
        Session-table column to read.
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    dict of str to str or None
        The value for each session folder, ``""`` for an empty cell, and ``None`` for a session
        the table does not list.

    Raises
    ------
    ValueError
        If ``compare_by`` is not one of the table's user columns.
    """
    table = read_session_table(output_root_folder=output_root_folder)
    user_columns = [column for column in table.columns if column != SESSION_COLUMN]
    if compare_by not in user_columns:
        raise ValueError(
            f"compare_by={compare_by!r} is not a column of the session table "
            f"{session_table_path(output_root_folder=output_root_folder)!r}; its columns are {user_columns}. "
            "Pick one of these columns, or add the column to the session table."
        )
    value_by_session = dict(zip(table[SESSION_COLUMN], table[compare_by], strict=True))
    return {
        session_folder: value_by_session.get(
            session_key(session_path=session_folder, input_root_folder=input_root_folder)
        )
        for session_folder in session_folders
    }


def define_groups(*, inputParameters: dict[str, object]) -> dict[str, list[str]]:
    """Split the selected sessions' runs into groups by their value in the compare-by column.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``compare_by``, ``session_folders``,
        ``selected_runs``, ``input_root_folder`` and ``output_root_folder``.

    Returns
    -------
    dict of str to list of str
        Member run folders for each group folder, ordered by group name (ignoring case). Members
        keep the order of ``session_folders``.

    Raises
    ------
    ValueError
        If ``compare_by`` is not a column of the session table, if a selected session is missing
        from the table or has no value in the column, if a value is not a usable group name, or
        if a session does not have exactly one selected run.
    """
    compare_by = inputParameters["compare_by"]
    input_root_folder = inputParameters["input_root_folder"]
    output_root_folder = inputParameters["output_root_folder"]
    session_folders = list(inputParameters["session_folders"])
    values = session_values(
        session_folders=session_folders,
        compare_by=compare_by,
        input_root_folder=input_root_folder,
        output_root_folder=output_root_folder,
    )

    unlisted = [session for session, value in values.items() if value is None]
    if unlisted:
        raise ValueError(
            f"These selected sessions have no row in the session table: {unlisted}. Add them to the session "
            "table, or deselect them before running Group Analysis."
        )
    unvalued = [session for session, value in values.items() if value == ""]
    if unvalued:
        raise ValueError(
            f"These selected sessions have no value in the session table's {compare_by!r} column: {unvalued}. "
            "Fill in their values, or deselect them before running Group Analysis."
        )
    for value in sorted(set(values.values())):
        # The value names the group's folder, so it must be a usable group name.
        try:
            validate_group_name(value)
        except ValueError as error:
            raise ValueError(
                f"The session table's {compare_by!r} value {value!r} cannot name a group folder: {error} "
                "Change the value in the session table."
            ) from error

    destination_directory = compare_by_folder(output_root_folder=output_root_folder, compare_by=compare_by)
    groups: dict[str, list[str]] = {}
    for value in sorted(set(values.values()), key=str.casefold):
        group_folder = group_folder_for_group(destination_directory=destination_directory, group_name=value)
        groups[group_folder] = []
    for session_folder, value in values.items():
        run_folders = select_run_folders(session_folder, inputParameters=inputParameters)
        if len(run_folders) != 1:
            raise ValueError(
                f"Session {session_folder!r} has {len(run_folders)} selected runs, but a group takes one run "
                "from each session. Select a single run for this session in the Output Folder Selection card."
            )
        group_folder = group_folder_for_group(destination_directory=destination_directory, group_name=value)
        groups[group_folder].append(run_folders[0])
    return groups


def compared_group_folders(*, compare_by: str | None, output_root_folder: str) -> list[str]:
    """Return the group folders already written for a compare-by column.

    Parameters
    ----------
    compare_by : str or None
        Session-table column the groups were made by, or None when no column is chosen.
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    list of str
        The ``<value>_group`` folders under the column's groups directory, sorted by group name;
        empty when no column is chosen or Group Analysis has not run for it.
    """
    if not compare_by:
        return []
    destination_directory = compare_by_folder(output_root_folder=output_root_folder, compare_by=compare_by)
    if not Path(destination_directory).is_dir():
        return []
    return discover_group_folders(destination_directory)
