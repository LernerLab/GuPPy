"""Step 6 orchestration: the Input Metadata page.

Opens one form for every selected session. What is entered for all sessions applies to every
session, except the fields read from a column of the project's session table, which take each
session's own cell, and the values entered for one session alone. Save writes each run folder a
NeuroConv-ready ``nwb_metadata.yaml`` holding its session's metadata resolved, which the Step 7
export reads as it is. Which fields are read from which columns is kept apart, in the output root
folder beside the session table.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import panel as pn

from ..frontend.metadata_selector import MetadataSelector
from ..utils import page_links
from ..utils.acquisition_format import (
    acquisition_supplies_session_start_time,
    resolve_session_source,
)
from ..utils.completed_steps import record_step_completion
from ..utils.nwb_metadata import (
    SESSION_TABLE_COLUMNS_KEY,
    Channel,
    combine_session_files,
    derive_channels,
    dump_yaml,
    load_yaml,
    session_file,
    session_metadata,
    session_table_column_mapping,
    union_channels,
    validate_metadata_dict,
)
from ..utils.session_table import (
    SESSION_COLUMN,
    read_session_table,
    session_key,
    session_table_path,
)
from ..utils.utils import run_folder_for_run, selected_session_runs
from ..utils.validation import validate_data_not_combined

logger = logging.getLogger(__name__)

# Each run folder's NWB metadata, ready for NeuroConv.
METADATA_FILENAME = "nwb_metadata.yaml"
# Which metadata fields are read from which session-table columns, kept beside the session table.
METADATA_COLUMNS_FILENAME = "guppy_metadata_columns.json"


@dataclass(frozen=True)
class MetadataSession:
    """One selected session and run whose export needs the metadata form."""

    session_path: str
    key: str
    run_folder: str
    label: str
    channels: list[Channel]
    require_session_start_time: bool


def metadata_yaml_path(*, run_folder: str) -> str:
    """Return where a run's NWB metadata is saved.

    Parameters
    ----------
    run_folder : str
        The run folder.

    Returns
    -------
    str
        ``<run folder>/nwb_metadata.yaml``.
    """
    return str(Path(run_folder) / METADATA_FILENAME)


def metadata_columns_path(*, output_root_folder: str) -> str:
    """Return where a project records which metadata fields are read from which session-table columns.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    str
        ``<output root>/guppy_metadata_columns.json``.
    """
    return str(Path(output_root_folder) / METADATA_COLUMNS_FILENAME)


def read_metadata_columns(*, output_root_folder: str) -> dict[str, dict[str, str]]:
    """Return which metadata fields a project reads from which session-table columns.

    Parameters
    ----------
    output_root_folder : str
        The project's output root folder.

    Returns
    -------
    dict
        ``{"NWBFile" | "Subject": {field: column}}``; empty when the project reads no field from the table.
    """
    path = Path(metadata_columns_path(output_root_folder=output_root_folder))
    return json.loads(path.read_text()) if path.exists() else {}


def session_table_values(
    *, metadata: dict, session_paths: list[str], input_root_folder: str, output_root_folder: str
) -> dict[str, dict[str, str]]:
    """Return each session's row of the session table, for the columns the metadata reads.

    Parameters
    ----------
    metadata : dict
        The project's metadata, naming the session-table column each per-session field is read from.
    session_paths : list of str
        The session folders to look up.
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder, which holds the session table.

    Returns
    -------
    dict of str to dict of str to str
        ``{session path: {column: cell}}``. Each row is empty when the metadata reads no column.

    Raises
    ------
    ValueError
        If the metadata reads a column the session table does not have, or a session is not in the
        session table.
    FileNotFoundError
        If the metadata reads a column but the project has no session table.
    """
    columns = sorted(
        {column for mapping in session_table_column_mapping(metadata).values() for column in mapping.values()}
    )
    if not columns:
        return {session_path: {} for session_path in session_paths}
    table = read_session_table(output_root_folder=output_root_folder)
    missing_columns = [column for column in columns if column not in table.columns]
    if missing_columns:
        raise ValueError(
            f"The NWB metadata reads the session-table columns {missing_columns}, which the session table "
            f"{session_table_path(output_root_folder=output_root_folder)!r} does not have. Add them to the table, "
            f"or link the fields to other columns in Input Metadata."
        )
    rows = table.set_index(SESSION_COLUMN)[columns]
    values = {}
    for session_path in session_paths:
        key = session_key(session_path=session_path, input_root_folder=input_root_folder)
        if key not in rows.index:
            raise ValueError(
                f"The session {key!r} is not in the session table "
                f"{session_table_path(output_root_folder=output_root_folder)!r}, so its per-session NWB metadata "
                f"cannot be read. Add a row for it."
            )
        values[session_path] = rows.loc[key].to_dict()
    return values


def metadata_errors(
    *, metadata: dict, sessions: list[MetadataSession], input_root_folder: str, output_root_folder: str
) -> list[str]:
    """Return the problems that would break the NWB export of any of the sessions.

    Each session is checked on the metadata it would be exported with: the shared values, its own
    session-table cells, its own values, and its own channels. A problem every session has is listed once; the
    others name the sessions they affect.

    Parameters
    ----------
    metadata : dict
        The project's metadata, as the form saves it.
    sessions : list of MetadataSession
        The sessions the metadata is for.
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder, which holds the session table.

    Returns
    -------
    list of str
        Human-readable problems; empty when every session can be exported.

    Raises
    ------
    ValueError
        If the session table cannot supply the columns the metadata reads; see :func:`session_table_values`.
    """
    values_by_session = session_table_values(
        metadata=metadata,
        session_paths=[session.session_path for session in sessions],
        input_root_folder=input_root_folder,
        output_root_folder=output_root_folder,
    )
    sessions_by_error: dict[str, list[str]] = {}
    for session in sessions:
        resolved = session_metadata(
            metadata=metadata,
            session=session.key,
            channels=session.channels,
            session_values=values_by_session[session.session_path],
        )
        for error in validate_metadata_dict(
            metadata=resolved, channels=session.channels, require_session_start_time=session.require_session_start_time
        ):
            sessions_by_error.setdefault(error, []).append(session.label)
    return [
        error if len(labels) == len(sessions) else f"{error} ({', '.join(labels)})"
        for error, labels in sessions_by_error.items()
    ]


def metadata_sessions(*, inputParameters: dict[str, object]) -> list[MetadataSession]:
    """Return the selected sessions whose export needs the metadata form.

    Sessions GuPPy processed out of an NWB file are left out: the export adds their outputs to the
    file they came from, which already carries everything the form collects.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``combine_data``, ``selected_runs``, and the root folders.

    Returns
    -------
    list of MetadataSession
        One per selected ``(session, run)`` read from raw acquisition files, in selection order.

    Raises
    ------
    ValueError
        If the pipeline was run with ``combine_data`` enabled, or if a selected session's source
        cannot be resolved.
    """
    validate_data_not_combined(combine_data=inputParameters["combine_data"])
    pairs = selected_session_runs(inputParameters=inputParameters)
    # Resolved once per session: a session already in NWB needs no metadata at all, and for the
    # rest the format decides whether the user must supply the session start time.
    source_by_session = {
        session_path: resolve_session_source(session_folder_path=session_path, inputParameters=inputParameters)
        for session_path, _run_name in pairs
    }
    sessions = []
    for session_path, run_name in pairs:
        acquisition_format, nwb_source = source_by_session[session_path]
        if nwb_source is not None:
            continue
        input_root_folder = inputParameters["input_root_folder"]
        output_root_folder = inputParameters["output_root_folder"]
        run_folder = run_folder_for_run(
            session_path, run_name, output_root_folder=output_root_folder, input_root_folder=input_root_folder
        )
        key = session_key(session_path=session_path, input_root_folder=input_root_folder)
        sessions.append(
            MetadataSession(
                session_path=session_path,
                key=key,
                run_folder=run_folder,
                label=f"{key} ({run_name})",
                channels=derive_channels(output_dir=run_folder),
                require_session_start_time=not acquisition_supplies_session_start_time(
                    session_folder_path=session_path, acquisition_format=acquisition_format
                ),
            )
        )
    return sessions


def build_metadata_template(
    *,
    sessions: list[MetadataSession],
    input_root_folder: str,
    output_root_folder: str,
    on_saved: Callable[[], None] | None = None,
) -> pn.template.BootstrapTemplate:
    """Build the metadata page for a set of sessions (without serving it).

    The form opens on the metadata saved in the sessions' run folders, the values most of them hold
    shown for all sessions and the others as each session's own. It offers each session for editing on
    its own when there is more than one. Save checks the metadata against every session and writes each
    run folder its session's resolved metadata.

    Parameters
    ----------
    sessions : list of MetadataSession
        The sessions the metadata is for; the form's channels are every channel any of them has.
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder, which holds the session table and the column links.
    on_saved : callable, optional
        Called with no arguments after the metadata is saved.

    Returns
    -------
    pn.template.BootstrapTemplate
        The configured page.
    """
    channels = union_channels(channel_lists=[session.channels for session in sessions])
    session_channels: dict[str, list[Channel]] = {}
    for session in sessions:
        session_channels.setdefault(session.key, []).append(session.channels)
    session_channels = {
        key: union_channels(channel_lists=channel_lists) for key, channel_lists in session_channels.items()
    }
    table_columns = []
    session_rows = {key: {} for key in session_channels}
    if Path(session_table_path(output_root_folder=output_root_folder)).exists():
        table = read_session_table(output_root_folder=output_root_folder).set_index(SESSION_COLUMN)
        table_columns = list(table.columns)
        session_rows.update({key: table.loc[key].to_dict() for key in session_channels if key in table.index})
    # One saved file per session stands for it; a session's runs hold the same metadata.
    files: dict[str, dict] = {}
    for session in sessions:
        path = metadata_yaml_path(run_folder=session.run_folder)
        if session.key not in files and Path(path).exists():
            files[session.key] = load_yaml(path)
    selector = MetadataSelector(
        channels=channels,
        initial_metadata=combine_session_files(
            files=files,
            column_mapping=read_metadata_columns(output_root_folder=output_root_folder),
            channels=channels,
        ),
        require_session_start_time=any(session.require_session_start_time for session in sessions),
        session_table_columns=table_columns,
        session_channels=session_channels,
        session_rows=session_rows,
    )
    title = sessions[0].label if len(sessions) == 1 else f"{len(sessions)} sessions"
    template = pn.template.BootstrapTemplate(title=f"Input Metadata - {title}")

    def _format_errors(errors: list[str]) -> str:
        return "####Alert !! \n Missing required metadata for NWB export:\n" + "\n".join(
            f"- {error}" for error in errors
        )

    def _errors(metadata: dict) -> list[str]:
        return metadata_errors(
            metadata=metadata,
            sessions=sessions,
            input_root_folder=input_root_folder,
            output_root_folder=output_root_folder,
        )

    def build_config(event: object = None) -> None:
        selector.refresh_link_options()
        try:
            built = selector.get_metadata()
            selector.show_preview()
            errors = _errors(built)
        except ValueError as exception:
            selector.set_alert_message(f"####Alert !! \n {exception}", is_error=True)
            return
        selector.set_alert_message(_format_errors(errors) if errors else "#### No alerts !!", is_error=bool(errors))

    def save(event: object = None) -> None:
        try:
            metadata = selector.get_metadata()
            errors = _errors(metadata)
        except ValueError as exception:
            selector.set_alert_message(f"####Alert !! \n {exception}", is_error=True)
            return
        if errors:
            selector.set_alert_message(_format_errors(errors), is_error=True)
            return
        values_by_session = session_table_values(
            metadata=metadata,
            session_paths=[session.session_path for session in sessions],
            input_root_folder=input_root_folder,
            output_root_folder=output_root_folder,
        )
        paths = []
        for session in sessions:
            path = metadata_yaml_path(run_folder=session.run_folder)
            dump_yaml(
                metadata=session_file(
                    metadata=metadata,
                    session=session.key,
                    channels=session.channels,
                    session_values=values_by_session[session.session_path],
                ),
                path=path,
            )
            paths.append(path)
        Path(output_root_folder).mkdir(parents=True, exist_ok=True)
        Path(metadata_columns_path(output_root_folder=output_root_folder)).write_text(
            json.dumps(metadata.get(SESSION_TABLE_COLUMNS_KEY, {}), indent=2) + "\n"
        )
        record_step_completion(folders=[session.run_folder for session in sessions], step="input_metadata")
        selector.set_path(paths[0] if len(paths) == 1 else f"{len(paths)} files, one per run folder: {paths[0]}, ...")
        selector.show_preview()
        selector.set_alert_message("#### No alerts !!", is_error=False)
        if on_saved is not None:
            on_saved()

    selector.attach_callbacks({"build_config": build_config, "save": save})
    template.main.append(selector.widget)
    return template


def orchestrate_metadata_page(
    inputParameters: dict[str, object], *, on_saved: Callable[[], None] | None = None
) -> None:
    """Build the metadata form for the selected sessions that need one, and offer it.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; see :func:`metadata_sessions`.
    on_saved : callable, optional
        Called with no arguments after the metadata is saved.

    Raises
    ------
    ValueError
        If the pipeline was run with ``combine_data`` enabled, or if a selected session's source
        cannot be resolved.
    """
    sessions = metadata_sessions(inputParameters=inputParameters)
    if not sessions:
        if selected_session_runs(inputParameters=inputParameters):
            message = (
                "No metadata form is needed: every selected session was processed out of an NWB file, "
                "which already carries the devices, the fiber photometry chain, and the session start "
                "time. Run Export to NWB to add the GuPPy outputs to it."
            )
            logger.info(message)
            if pn.state.notifications is not None:
                pn.state.notifications.info(message, duration=0)
        return
    template = build_metadata_template(
        sessions=sessions,
        input_root_folder=inputParameters["input_root_folder"],
        output_root_folder=inputParameters["output_root_folder"],
        on_saved=on_saved,
    )
    name = sessions[0].label if len(sessions) == 1 else f"{len(sessions)} sessions"
    page_links.offer_template(name=name, template=template)
