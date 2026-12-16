"""Groups defined by a column of the project's session table, or by run name.

Each chosen "group by" column splits the selected sessions by their value in that column: the
sessions sharing a value form one group, named after the value. Each group's members are the
selected runs of its sessions. Comparing by run name instead makes one group per selected run name,
holding each selected session's run of that name. The groups of one column are written side by side under
``<output root>/groups/<column>/<value>_group``, so groups made from different columns never
collide.
"""

from pathlib import Path

from .session_table import (
    RUN_NAME_COLUMN,
    SESSION_COLUMN,
    SESSION_UNIT,
    read_session_table,
    session_key,
    session_table_path,
)
from .utils import (
    discover_group_folders,
    group_folder_for_group,
    parse_run_name,
    select_run_folders,
    validate_group_name,
)

GROUPS_FOLDER_NAME = "groups"


def group_by_columns(*, output_root_folder: str) -> list[str]:
    """Return what a group comparison can be made by: run name, then the session table's columns.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    list of str
        ``"run name"`` followed by the table's user columns in file order, or ``"run name"`` alone
        when the project has no session table.
    """
    if not Path(session_table_path(output_root_folder=output_root_folder)).exists():
        return [RUN_NAME_COLUMN]
    table = read_session_table(output_root_folder=output_root_folder)
    return [RUN_NAME_COLUMN] + [column for column in table.columns if column != SESSION_COLUMN]


def group_by_folder(*, output_root_folder: str, group_by: str) -> str:
    """Return the directory the groups of one group-by column are written into.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.
    group_by : str
        Session-table column the groups are made by.

    Returns
    -------
    str
        ``<output root>/groups/<group_by>``.
    """
    return str(Path(output_root_folder) / GROUPS_FOLDER_NAME / group_by)


def session_values(
    *, session_folders: list[str], group_by: str, input_root_folder: str, output_root_folder: str
) -> dict[str, str | None]:
    """Return each session's value in a session-table column.

    Parameters
    ----------
    session_folders : list of str
        Paths of the session folders to look up.
    group_by : str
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
        If ``group_by`` is not one of the table's user columns.
    """
    table = read_session_table(output_root_folder=output_root_folder)
    user_columns = [column for column in table.columns if column != SESSION_COLUMN]
    if group_by not in user_columns:
        raise ValueError(
            f"group_by={group_by!r} is not a column of the session table "
            f"{session_table_path(output_root_folder=output_root_folder)!r}; its columns are {user_columns}. "
            "Pick one of these columns, or add the column to the session table."
        )
    value_by_session = dict(zip(table[SESSION_COLUMN], table[group_by], strict=True))
    return {
        session_folder: value_by_session.get(
            session_key(session_path=session_folder, input_root_folder=input_root_folder)
        )
        for session_folder in session_folders
    }


def define_groups(*, inputParameters: dict[str, object]) -> dict[str, list[str]]:
    """Split the selected runs into groups by each group-by column, or by run name.

    Each column makes its own groups, written side by side under that column's groups directory.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``group_by`` (the list of columns), ``session_folders``,
        ``selected_runs``, ``input_root_folder`` and ``output_root_folder``.

    Returns
    -------
    dict of str to list of str
        Member run folders for each group folder, column by column in the order of ``group_by`` and
        by group name (ignoring case) within a column. Members keep the order of ``session_folders``.

    Raises
    ------
    ValueError
        If a column is not a column of the session table, if a selected session is missing from the
        table or has no value in a column, if a value is not a usable group name, or, when comparing
        by a column, if a session does not have exactly one selected run.
    """
    groups: dict[str, list[str]] = {}
    for group_by in inputParameters["group_by"]:
        groups.update(_groups_for_column(group_by=group_by, inputParameters=inputParameters))
    return groups


def _groups_for_column(*, group_by: str, inputParameters: dict[str, object]) -> dict[str, list[str]]:
    session_folders = list(inputParameters["session_folders"])
    if group_by == RUN_NAME_COLUMN:
        members_by_value = _members_by_run_name(session_folders=session_folders, inputParameters=inputParameters)
    else:
        members_by_value = _members_by_column_value(
            group_by=group_by, session_folders=session_folders, inputParameters=inputParameters
        )

    for value in sorted(members_by_value):
        # The value names the group's folder, so it must be a usable group name.
        try:
            validate_group_name(value)
        except ValueError as error:
            raise ValueError(
                f"The {group_by!r} value {value!r} cannot name a group folder: {error} "
                "Change the value in the session table, or group by another column."
            ) from error

    destination_directory = group_by_folder(output_root_folder=inputParameters["output_root_folder"], group_by=group_by)
    return {
        group_folder_for_group(destination_directory=destination_directory, group_name=value): members_by_value[value]
        for value in sorted(members_by_value, key=str.casefold)
    }


def _members_by_run_name(*, session_folders: list[str], inputParameters: dict[str, object]) -> dict[str, list[str]]:
    members_by_value: dict[str, list[str]] = {}
    for session_folder in session_folders:
        for run_folder in select_run_folders(session_folder, inputParameters=inputParameters):
            members_by_value.setdefault(parse_run_name(run_folder), []).append(run_folder)
    return members_by_value


def _filled_session_values(
    *, column: str, session_folders: list[str], inputParameters: dict[str, object]
) -> dict[str, str]:
    """Return each session's value in a session-table column, requiring every session to have one."""
    values = session_values(
        session_folders=session_folders,
        group_by=column,
        input_root_folder=inputParameters["input_root_folder"],
        output_root_folder=inputParameters["output_root_folder"],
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
            f"These selected sessions have no value in the session table's {column!r} column: {unvalued}. "
            "Fill in their values, or deselect them before running Group Analysis."
        )
    return values


def selected_run_units(*, inputParameters: dict[str, object]) -> dict[str, str]:
    """Return each selected run's unit of analysis.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``unit_of_analysis`` (``"Session"`` or a session-table
        column), ``group_by``, ``session_folders``, ``selected_runs``, ``input_root_folder`` and
        ``output_root_folder``.

    Returns
    -------
    dict of str to str
        For every selected run folder, its session's value in the ``unit_of_analysis`` column, or, when the
        unit of analysis is the session, the session's ``session`` value, so runs of one session share it.

    Raises
    ------
    ValueError
        If the unit-of-analysis column is also chosen to group by, if it is not a column of the session
        table, or if a selected session is missing from the table or has no value in it.
    """
    unit_of_analysis = inputParameters["unit_of_analysis"]
    session_folders = list(inputParameters["session_folders"])
    if unit_of_analysis == SESSION_UNIT:
        return {
            run_folder: session_key(session_path=session_folder, input_root_folder=inputParameters["input_root_folder"])
            for session_folder in session_folders
            for run_folder in select_run_folders(session_folder, inputParameters=inputParameters)
        }
    if unit_of_analysis in inputParameters["group_by"]:
        raise ValueError(
            f"{unit_of_analysis!r} is chosen both to group by and as the unit of analysis. Each group holds a "
            "single value of a column it is grouped by, so averaging into that column's values leaves one sample "
            "per group. Choose another unit of analysis in the Home tab's Significance Testing section."
        )
    values = _filled_session_values(
        column=unit_of_analysis, session_folders=session_folders, inputParameters=inputParameters
    )
    return {
        run_folder: values[session_folder]
        for session_folder in session_folders
        for run_folder in select_run_folders(session_folder, inputParameters=inputParameters)
    }


def _members_by_column_value(
    *, group_by: str, session_folders: list[str], inputParameters: dict[str, object]
) -> dict[str, list[str]]:
    values = _filled_session_values(column=group_by, session_folders=session_folders, inputParameters=inputParameters)
    members_by_value: dict[str, list[str]] = {}
    for session_folder, value in values.items():
        run_folders = select_run_folders(session_folder, inputParameters=inputParameters)
        if len(run_folders) != 1:
            raise ValueError(
                f"Session {session_folder!r} has {len(run_folders)} selected runs, but a group made by a session-table "
                "column takes one run from each session. Select a single run for this session in the Output Folder "
                "Selection card, or group by run name."
            )
        members_by_value.setdefault(value, []).append(run_folders[0])
    return members_by_value


def existing_group_folders(*, group_by: list[str], output_root_folder: str) -> list[str]:
    """Return the group folders already written for the group-by columns.

    Parameters
    ----------
    group_by : list of str
        Session-table columns the groups were made by; empty when none is chosen.
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    list of str
        The ``<value>_group`` folders under each column's groups directory, column by column and
        sorted by group name within a column; a column Group Analysis has not run for adds none.
    """
    group_folders = []
    for column in group_by:
        destination_directory = group_by_folder(output_root_folder=output_root_folder, group_by=column)
        if Path(destination_directory).is_dir():
            group_folders += discover_group_folders(destination_directory)
    return group_folders
