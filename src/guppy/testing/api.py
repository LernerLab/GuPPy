"""
Python API for GuPPy pipeline steps.

Save Input Parameters (automatic provenance)
- Writes GuPPyParamtersUsed.json into each selected data folder.
- In the GUI this snapshot is now written automatically by each numbered step;
  ``save_parameters_snapshot`` exposes the same write directly for tests/scripts.

This module is intentionally minimal and non-invasive.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from guppy.analysis.standard_io import write_tonic_to_hdf5
from guppy.analysis.tonic import compute_tonic_means
from guppy.frontend.store_labeling_instructions import StoreLabelingInstructionsNPM
from guppy.frontend.tonic_epochs import load_site_traces
from guppy.frontend.visualization_page import VisualizationPage
from guppy.orchestration.assigned_parameters import (
    assign_parameters as assign_parameters_to_selected_runs,
)
from guppy.orchestration.export_nwb import orchestrate_export_nwb
from guppy.orchestration.group_analysis import run_group_analysis_step
from guppy.orchestration.home import build_homepage
from guppy.orchestration.import_custom_events import orchestrate_custom_events_page
from guppy.orchestration.metadata import orchestrate_metadata_page
from guppy.orchestration.preprocess import (
    run_preprocess_step,
    run_remove_artifacts_step,
)
from guppy.orchestration.psth import run_psth_step
from guppy.orchestration.read_raw_data import run_read_raw_data_step
from guppy.orchestration.run_through import run_steps_2_to_4 as run_steps_2_to_4_worker
from guppy.orchestration.save_parameters import (
    build_analysis_parameters,
    save_parameters,
)
from guppy.orchestration.store_labeling import build_store_labeling_templates
from guppy.orchestration.visualize import visualizeResults
from guppy.utils import page_links
from guppy.utils.session_table import (
    SESSION_COLUMN,
    SESSION_UNIT,
    read_session_table,
    session_key,
    session_table_path,
    write_session_table,
)
from guppy.utils.utils import (
    discover_run_folders,
    resolve_run_folders,
)

# Name of the output directory the headless steps write into, beside the sessions they
# select. Real users pick this directory themselves; the steps here need a fixed
# convention so tests can find what a step wrote.
TEST_OUTPUT_DIRECTORY_NAME = "guppy_output"


def default_output_root_folder(*, base_dir: str) -> str:
    """Return the output root folder the headless steps write into for ``base_dir``.

    Parameters
    ----------
    base_dir : str
        Input root folder the session folders sit under.

    Returns
    -------
    str
        Path of the output root folder.
    """
    return str(Path(base_dir) / TEST_OUTPUT_DIRECTORY_NAME)


def locate_run_folder(
    *, session: str, input_root_folder: str | None = None, output_root_folder: str | None = None
) -> str:
    """Return the run folder Step 1 wrote for ``session``.

    Parameters
    ----------
    session : str
        Session folder the run was created for.
    input_root_folder : str or None, optional
        Input root folder the session was selected under. ``None`` (the default) uses the
        session's parent directory, which is where the headless steps put it.
    output_root_folder : str or None, optional
        Directory the mirrored output tree was written into. ``None`` (the default)
        uses the headless steps' own output directory for ``input_root_folder``.

    Returns
    -------
    str
        Path of the session's first run folder holding a ``storesList.csv``.
    """
    if input_root_folder is None:
        input_root_folder = str(Path(session).parent)
    if output_root_folder is None:
        output_root_folder = default_output_root_folder(base_dir=input_root_folder)
    run_folders = discover_run_folders(
        str(session), output_root_folder=output_root_folder, input_root_folder=input_root_folder
    )
    assert run_folders, f"no output directory was created for {session} in {output_root_folder}"
    for run_folder in run_folders:
        if (Path(run_folder) / "storesList.csv").exists():
            return run_folder
    raise AssertionError(f"no output directory for {session} in {output_root_folder} contains storesList.csv")


def _point_form_at_output_directory(*, template: object, base_dir: str) -> None:
    """Set the form's input root folder and output directory to the headless steps' convention.

    Parameters
    ----------
    template : pn.template.BootstrapTemplate
        Homepage template exposing ``_widgets``.
    base_dir : str
        Input root folder the session folders sit under.
    """
    output_root_folder = default_output_root_folder(base_dir=base_dir)
    Path(output_root_folder).mkdir(parents=True, exist_ok=True)
    template._widgets["input_root_selector"].value = [base_dir]
    template._widgets["output_root_selector"].value = [output_root_folder]


def _validate_sessions_under_base_dir(*, abs_sessions: list[str], base_dir: str) -> None:
    """Validate that every session directory exists and lives somewhere under ``base_dir``.

    Sessions need not be siblings: ``base_dir`` only has to contain them, so a run can
    mix sessions kept in different sub-directories of a shared input root folder.

    Parameters
    ----------
    abs_sessions : list of str
        Absolute paths to the selected session directories.
    base_dir : str
        Absolute path to the root the FileSelector is initialized with.

    Raises
    ------
    ValueError
        If a session is missing, is not a directory, or lies outside ``base_dir``.
    """
    for session in abs_sessions:
        if not Path(session).is_dir():
            raise ValueError(f"Session path does not exist or is not a directory: {session}")
        if os.path.commonpath([base_dir, session]) != base_dir:
            raise ValueError(
                f"All selected_folders must live under base_dir. "
                f"Got session {session!r}, which is outside {base_dir!r}"
            )


def _normalize_selected_runs(
    selected_runs: dict[str, list[str]],
    abs_sessions: list[str],
    *,
    parameter_name: str = "selected_runs",
) -> dict[str, list[str]]:
    """Validate and absolute-ify session keys in a selected_runs mapping.

    Every session in ``abs_sessions`` must appear as a key with a non-empty
    list of run-name suffixes.
    """
    if not isinstance(selected_runs, dict):
        raise ValueError(
            f"{parameter_name} must be a dict[session_path, list[run_name]]; " f"got {type(selected_runs).__name__}."
        )
    normalized: dict[str, list[str]] = {}
    abs_sessions_set = set(abs_sessions)
    for session_key, run_names in selected_runs.items():
        absolute = str(Path(session_key).resolve())
        if absolute not in abs_sessions_set:
            raise ValueError(
                f"{parameter_name} key {session_key!r} is not in selected_folders; "
                f"expected one of {sorted(abs_sessions_set)!r}."
            )
        if (
            not isinstance(run_names, list)
            or not run_names
            or not all(isinstance(run_name, str) and run_name for run_name in run_names)
        ):
            raise ValueError(
                f"{parameter_name}[{session_key!r}] must be a non-empty list of non-empty strings; "
                f"got {run_names!r}."
            )
        normalized[absolute] = list(run_names)
    missing = sorted(abs_sessions_set - normalized.keys())
    if missing:
        raise ValueError(
            f"{parameter_name} is missing entries for sessions {missing!r}; "
            "every selected session must specify at least one run name."
        )
    return normalized


def save_parameters_snapshot(*, base_dir: str, selected_folders: Iterable[str]) -> None:
    """
    Write ``GuPPyParamtersUsed.json`` into each selected folder (provenance snapshot).

    In the GUI this snapshot is now written automatically by each consuming step
    (steps 1–4); this helper exposes the same ``save_parameters`` write directly
    for tests and scripted provenance. It builds the form headlessly (rooting the
    file selectors at ``base_dir``), sets the FileSelector to
    ``selected_folders``, and calls ``save_parameters`` with the current
    parameters.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to analyze. All must reside
        somewhere under ``base_dir``.

    Raises
    ------
    RuntimeError
        If the template does not expose the required testing hooks
        (``_hooks['getInputParameters']`` and ``_widgets['files_1']``).
    """
    # Build the template headlessly
    template = build_homepage()

    # Sanity checks: ensure hooks/widgets exposed
    if not hasattr(template, "_hooks") or "getInputParameters" not in template._hooks:
        raise RuntimeError("build_homepage did not expose 'getInputParameters' hook")
    if not hasattr(template, "_widgets") or "files_1" not in template._widgets:
        raise RuntimeError("build_homepage did not expose 'files_1' widget")

    # Select folders and write the parameter snapshot, mirroring the per-step auto-write.
    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = list(selected_folders)
    save_parameters(inputParameters=template._hooks["getInputParameters"]())


def assign_parameters(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    selected_runs: dict[str, list[str]],
    parameters: dict[str, object],
) -> None:
    """
    Assign parameters to the selected runs, as pressing 'Assign to Selected Runs' does.

    Builds the form headlessly, selects ``selected_folders`` and ``selected_runs``,
    overwrites the card's values with ``parameters``, and writes the result as each
    selected run's ``GuPPyAssignedParameters.json``.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories whose runs are assigned.
    selected_runs : dict[str, list[str]]
        Per-session run names to assign to.
    parameters : dict
        Input-parameter keys to set in place of the card's defaults (e.g.
        ``{"timeForLightsTurnOn": 5.0}``).
    """
    template = build_homepage()
    abs_sessions = [str(Path(session).resolve()) for session in selected_folders]
    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = abs_sessions
    input_params = template._hooks["getInputParameters"]()
    input_params["selected_runs"] = _normalize_selected_runs(selected_runs, abs_sessions)
    input_params.update(parameters)
    assign_parameters_to_selected_runs(
        inputParameters=input_params, analysis_parameters=build_analysis_parameters(inputParameters=input_params)
    )


def import_custom_events(
    *, base_dir: str, selected_folders: Iterable[str], custom_events_map: dict[str, dict[str, list[float]]]
) -> None:
    """Write custom event CSVs into sessions via the actual Panel-backed logic, headlessly.

    Mirrors the optional "Import Custom Events" step: builds the form
    headlessly (rooting the file selectors at ``base_dir``), sets the
    FileSelector to ``selected_folders``, injects ``custom_events_map``, and calls
    ``orchestrate_custom_events_page``. Each event is written as a
    GuPPy-compatible ``<name>.csv`` into its session folder. This is an unnumbered,
    optional step, so it is not part of the numbered ``step1``–``step5`` sequence.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to write events into.
    custom_events_map : dict[str, dict[str, list[float]]]
        Mapping from session-folder name to ``{event_name: [timestamps]}``. Events
        are written only into sessions present as keys.

    Raises
    ------
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    template = build_homepage()

    if not hasattr(template, "_hooks") or "getInputParameters" not in template._hooks:
        raise RuntimeError("build_homepage did not expose 'getInputParameters' hook")
    if not hasattr(template, "_widgets") or "files_1" not in template._widgets:
        raise RuntimeError("build_homepage did not expose 'files_1' widget")

    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = list(selected_folders)
    input_params = template._hooks["getInputParameters"]()
    input_params["custom_events_map"] = custom_events_map
    orchestrate_custom_events_page(input_params)


def _parse_store_label(*, store_label: str) -> tuple[str, str]:
    """Split a store label into the Label Stores page's row type and name.

    Parameters
    ----------
    store_label : str
        Store label such as ``"signal_DMS"``, ``"control_DMS"``,
        ``"covariate_akinesia"``, or an event-TTL name.

    Returns
    -------
    tuple of (str, str)
        The row type (one of ``"signal"``, ``"control"``, ``"behavioral covariate"``,
        ``"event TTLs"``) and the name entered in that row's textbox. Event-TTL
        labels are returned verbatim as the name.
    """
    if store_label.startswith("signal_"):
        return "signal", store_label[len("signal_") :]
    if store_label.startswith("control_"):
        return "control", store_label[len("control_") :]
    if store_label.startswith("covariate_"):
        return "behavioral covariate", store_label[len("covariate_") :]
    return "event TTLs", store_label


def _raise_on_alert(*, selector: object) -> None:
    """Surface the Label Stores page's alert as a ValueError.

    Parameters
    ----------
    selector : StoreLabelingSelector
        The page's selector component; its alert pane holds ``"#### No alerts !!"``
        when the last action succeeded.

    Raises
    ------
    ValueError
        With the alert text, when the page reported a problem.
    """
    if selector.alert.object != "#### No alerts !!":
        raise ValueError(selector.alert.object)


def _drive_npm_configuration_form(
    *,
    template: object,
    npm_timestamp_column_name: str | None,
    npm_time_unit: str | None,
    npm_split_events: list[bool] | None,
) -> None:
    """Fill in and confirm the Label Stores page's NPM configuration form.

    Parameters
    ----------
    template : pn.template.BootstrapTemplate
        Label Stores page built by ``build_store_labeling_templates`` for NPM sessions.
    npm_timestamp_column_name : str or None
        Timestamp column to select; requires the session to offer more than one.
    npm_time_unit : str or None
        Time unit to select; ``None`` keeps the form's default.
    npm_split_events : list of bool or None
        Per-file split-events answers; ``None`` keeps the form's defaults.

    Raises
    ------
    ValueError
        When a supplied value has no form widget to receive it.
    """
    instructions = template._widgets["instructions"]
    multiple_event_ttls = instructions.multiple_event_ttls
    if npm_split_events is not None:
        if len(npm_split_events) != len(multiple_event_ttls):
            raise ValueError(
                f"npm_split_events has {len(npm_split_events)} entries but the session has "
                f"{len(multiple_event_ttls)} NPM files; provide one boolean per file."
            )
        for file_index, split in enumerate(npm_split_events):
            checkbox = instructions.split_event_checkboxes.get(file_index)
            if checkbox is not None:
                checkbox.value = bool(split)
            elif split:
                raise ValueError(
                    f"npm_split_events[{file_index}] is True but NPM file {file_index} has only one "
                    "event TTL, so there is nothing to split."
                )
    if npm_timestamp_column_name is not None:
        if instructions.timestamp_column_select is None:
            raise ValueError(
                f"npm_timestamp_column_name={npm_timestamp_column_name!r} was supplied but the "
                "session's NPM files offer only one timestamp column."
            )
        instructions.timestamp_column_select.value = npm_timestamp_column_name
    if npm_time_unit is not None:
        instructions.time_unit_select.value = npm_time_unit
    template._hooks["confirm_npm_configuration"]()


def _drive_store_labeling_page(
    *,
    template: object,
    store_id_to_store_label: dict[str, str],
    run_name: str | None,
    run_name_policy: str,
) -> None:
    """Drive one Label Stores page to save storesList.csv in each of its sessions.

    Sets the page's widgets to encode ``store_id_to_store_label``, clicks through
    the same callbacks the GUI uses, and raises the page's alert as a
    ``ValueError`` whenever an action fails.

    Parameters
    ----------
    template : pn.template.BootstrapTemplate
        Page built by ``build_store_labeling_templates`` (NPM form already
        confirmed, when present).
    store_id_to_store_label : dict of {str: str}
        Mapping from store_ids to store labels; insertion order becomes the
        storesList.csv column order.
    run_name : str or None
        Explicit run name, or ``None`` for the lowest integer no session on the page uses.
    run_name_policy : {"create", "overwrite"}
        Collision behavior for an explicit ``run_name``.
    """
    selector = template._widgets["selector"]

    available_store_ids = list(selector.cross_selector.options)
    missing = [store_id for store_id in store_id_to_store_label if store_id not in available_store_ids]
    if missing:
        raise ValueError(
            f"store_id_to_store_label contains store_ids not discovered in {template._session_folders!r}: {missing}. "
            f"Available store_ids: {available_store_ids}."
        )
    selector.cross_selector.value = list(store_id_to_store_label)
    selector.update_options.clicks += 1

    # Two passes: control rows reference their paired signal row by widget key, and those
    # options exist only after every signal row carries its type and name.
    signal_key_by_name: dict[str, str] = {}
    control_rows: list[tuple[str, str, str]] = []
    for i, (store_id, store_label) in enumerate(store_id_to_store_label.items()):
        widget_key = f"{store_id}_{i}"
        row_type, name = _parse_store_label(store_label=store_label)
        selector.store_id_dropdowns[widget_key].value = row_type
        if row_type == "control":
            control_rows.append((widget_key, store_label, name))
            continue
        selector.store_id_textboxes[widget_key].value = name
        if row_type == "signal":
            signal_key_by_name[name] = widget_key
    for widget_key, store_label, name in control_rows:
        signal_key = signal_key_by_name.get(name)
        if signal_key is None:
            raise ValueError(
                f"store label {store_label!r} has no matching 'signal_{name}' in store_id_to_store_label; "
                "a control channel inherits its name from its paired signal."
            )
        selector.store_id_control_refs[widget_key].value = signal_key

    selector.show_config_button.clicks += 1
    _raise_on_alert(selector=selector)

    selector.overwrite_mode.value = "over_write_file"
    existing_run_names = list(selector.select_location.options.values())
    if run_name_policy == "overwrite" and run_name in existing_run_names:
        selector.select_location.value = run_name
    else:
        # "create" policy, or overwriting a run no session has yet. The page opens with the lowest
        # free integer as its run name, which stands when no run_name is given.
        selector.overwrite_mode.value = "create_new_file"
        if run_name:
            selector.run_name.value = run_name
            _raise_on_alert(selector=selector)

    template._hooks["save_button"]()
    _raise_on_alert(selector=selector)


def step1(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    store_id_to_store_label: dict[str, str],
    isosbestic_control: bool = True,
    npm_timestamp_column_name: str | None = None,
    npm_time_unit: str | None = None,
    npm_split_events: list[bool] | None = None,
    dandi_uri_map: dict[str, str] | None = None,
    run_name: str | None = None,
    run_name_policy: Literal["create", "overwrite"] = "create",
) -> None:
    """
    Run pipeline Step 1 (Label Stores) by driving the real Panel pages headlessly.

    Builds the homepage template rooted at ``base_dir``, sets the FileSelector to
    ``selected_folders``, retrieves the full input parameters via
    ``getInputParameters()``, then builds the Label Stores pages, one per group of
    sessions sharing a store signature, and drives each page's widgets and save
    callback to encode ``store_id_to_store_label``, the exact code path the GUI's
    save button exercises.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    store_id_to_store_label : dict[str, str]
        Mapping from raw store_ids (e.g., "Dv1A") to store labels
        (e.g., "control_DMS"). Insertion order is preserved.
    isosbestic_control : bool
        Whether isosbestic-control naming applies; when True every signal in the
        mapping must have a paired control.
    npm_timestamp_column_name : str | None
        Timestamp column to use in NPM files that offer more than one. None to use the first.
    npm_time_unit : str | None
        Unit of the NPM session's timestamps (e.g., 'seconds', 'milliseconds'), applied to every
        file in the folder. None defaults to seconds.
    npm_split_events : list[bool] | None
        List of booleans indicating whether to split events for NPM files, one per CSV file. None if not applicable.

    Raises
    ------
    ValueError
        If validation fails (e.g., empty mapping, invalid directories, a session
        outside base_dir, or a mapping the page cannot express), or when the page
        reports an alert while being driven.
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    # Validate base_dir
    if not isinstance(base_dir, str) or not base_dir:
        raise ValueError("base_dir must be a non-empty string")
    base_dir = str(Path(base_dir).resolve())
    if not Path(base_dir).is_dir():
        raise ValueError(f"base_dir does not exist or is not a directory: {base_dir}")

    # Validate selected_folders
    sessions = list(selected_folders or [])
    if not sessions:
        raise ValueError("selected_folders must be a non-empty iterable of session directories")
    abs_sessions = [str(Path(session).resolve()) for session in sessions]
    _validate_sessions_under_base_dir(abs_sessions=abs_sessions, base_dir=base_dir)

    # Validate store_id_to_store_label
    if not isinstance(store_id_to_store_label, dict) or not store_id_to_store_label:
        raise ValueError("store_id_to_store_label must be a non-empty dict[str, str]")
    for store_id, store_label in store_id_to_store_label.items():
        if not isinstance(store_id, str) or not store_id.strip():
            raise ValueError(
                f"Invalid store_id key: {store_id!r}. Keys must be non-empty strings (the store id "
                "from the acquisition file)."
            )
        if not isinstance(store_label, str) or not store_label.strip():
            raise ValueError(
                f"Invalid store_label for store_id {store_id!r}: {store_label!r}. Values must be non-empty "
                "strings (the store label such as 'control_DMS' or 'signal_NAc')."
            )

    if run_name_policy not in ("create", "overwrite"):
        raise ValueError(f"run_name_policy must be 'create' or 'overwrite'; got {run_name_policy!r}.")

    # Headless build: construct the template rooted at base_dir
    homepage = build_homepage()

    # Ensure hooks/widgets exposed
    if not hasattr(homepage, "_hooks") or "getInputParameters" not in homepage._hooks:
        raise RuntimeError("savingInputParameters did not expose 'getInputParameters' hook")
    if not hasattr(homepage, "_widgets") or "files_1" not in homepage._widgets:
        raise RuntimeError("savingInputParameters did not expose 'files_1' widget")

    # Select folders and fetch input parameters
    _point_form_at_output_directory(template=homepage, base_dir=base_dir)
    homepage._widgets["files_1"].value = abs_sessions
    input_params = homepage._hooks["getInputParameters"]()

    input_params["isosbestic_control"] = isosbestic_control

    # Inject DANDI mode and URI map for streaming
    if dandi_uri_map is not None:
        input_params["mode"] = "dandi"
        input_params["dandi_uri_map"] = dandi_uri_map
    else:
        input_params["mode"] = "local"

    # Drive each Label Stores page exactly as the GUI does.
    for template in build_store_labeling_templates(input_params):
        if isinstance(template._widgets["instructions"], StoreLabelingInstructionsNPM):
            _drive_npm_configuration_form(
                template=template,
                npm_timestamp_column_name=npm_timestamp_column_name,
                npm_time_unit=npm_time_unit,
                npm_split_events=npm_split_events,
            )
        elif not (npm_timestamp_column_name is None and npm_time_unit is None and npm_split_events is None):
            raise ValueError(
                f"NPM parameters were supplied but sessions {template._session_folders!r} contain no NPM data, "
                "so there is no NPM configuration form to receive them."
            )
        _drive_store_labeling_page(
            template=template,
            store_id_to_store_label=store_id_to_store_label,
            run_name=run_name,
            run_name_policy=run_name_policy,
        )


def step2(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    npm_timestamp_column_name: str | None = None,
    npm_time_unit: str | None = None,
    npm_split_events: list[bool] | None = None,
    number_of_cores: int = 1,
    dandi_uri_map: dict[str, str] | None = None,
    selected_runs: dict[str, list[str]],
) -> None:
    """
    Run pipeline Step 2 (Read Raw Data) via the actual Panel-backed logic, headlessly.

    This builds the template headlessly (rooting the file selectors at
    ``base_dir``), sets the FileSelector to ``selected_folders``, retrieves
    the full input parameters via ``getInputParameters()``, and calls the
    Step 2 entry point ``run_read_raw_data_step(input_params)`` that the
    UI invokes on its background worker thread. No GUI is spawned.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    npm_timestamp_column_name : str | None
        Timestamp column to use in NPM files that offer more than one. None to use the first.
    npm_time_unit : str | None
        Unit of the NPM session's timestamps (e.g., 'seconds', 'milliseconds'), applied to every
        file in the folder. None defaults to seconds.
    npm_split_events : list[bool] | None
        List of booleans indicating whether to split events for NPM files, one per CSV file. None if not applicable.
    number_of_cores : int
        Number of worker processes to use for parallel data reading. Defaults to ``1``
        (single-process) to avoid multiprocessing conflicts in test environments.

    Raises
    ------
    ValueError
        If validation fails (e.g., empty iterable, invalid directories, or a session outside base_dir).
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    # Validate base_dir
    if not isinstance(base_dir, str) or not base_dir:
        raise ValueError("base_dir must be a non-empty string")
    base_dir = str(Path(base_dir).resolve())
    if not Path(base_dir).is_dir():
        raise ValueError(f"base_dir does not exist or is not a directory: {base_dir}")

    # Validate selected_folders
    sessions = list(selected_folders or [])
    if not sessions:
        raise ValueError("selected_folders must be a non-empty iterable of session directories")
    abs_sessions = [str(Path(session).resolve()) for session in sessions]
    _validate_sessions_under_base_dir(abs_sessions=abs_sessions, base_dir=base_dir)

    # Headless build: construct the template rooted at base_dir
    template = build_homepage()

    # Ensure hooks/widgets exposed
    if not hasattr(template, "_hooks") or "getInputParameters" not in template._hooks:
        raise RuntimeError("savingInputParameters did not expose 'getInputParameters' hook")
    if not hasattr(template, "_widgets") or "files_1" not in template._widgets:
        raise RuntimeError("savingInputParameters did not expose 'files_1' widget")

    # Select folders and fetch input parameters
    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = abs_sessions
    input_params = template._hooks["getInputParameters"]()

    # Inject explicit NPM parameters
    input_params["npm_timestamp_column_name"] = npm_timestamp_column_name
    input_params["npm_time_unit"] = npm_time_unit
    input_params["npm_split_events"] = npm_split_events

    # Override parallelism — default 1 keeps tests single-process
    input_params["numberOfCores"] = number_of_cores

    # Per-session output-directory subset filter — every session must have at least one run name.
    input_params["selected_runs"] = _normalize_selected_runs(selected_runs, abs_sessions)

    # Inject DANDI mode and URI map for streaming
    if dandi_uri_map is not None:
        input_params["mode"] = "dandi"
        input_params["dandi_uri_map"] = dandi_uri_map
    else:
        input_params["mode"] = "local"

    # Call the Step 2 entry point the GUI runs
    run_read_raw_data_step(input_params)


def _build_preprocess_input_parameters(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    npm_timestamp_column_name: str | None,
    npm_time_unit: str | None,
    npm_split_events: list[bool] | None,
    combine_data: bool,
    zscore_method: str,
    baseline_window_start: int,
    baseline_window_end: int,
    isosbestic_control: bool,
    control_fit_method: Literal["IRWLS", "OLS"],
    pair_timestamps_channel: Literal["signal", "control"],
    control_fit_window_mode: Literal["full trace", "baseline epoch"],
    control_fit_window_start: int,
    control_fit_window_end: int,
    photobleaching_detrend: bool,
    time_for_lights_turn_on: float,
    selected_runs: dict[str, list[str]],
    parameter_mode: Literal["live", "assigned"] = "live",
) -> tuple[dict[str, object], list[str], dict[str, list[str]]]:
    """
    Build the input-parameter dict the preprocessing workers consume, headlessly.

    Validates the folder arguments, builds the Panel template rooted at ``base_dir``,
    retrieves ``getInputParameters()``, and overwrites the keys the caller specified.

    Returns
    -------
    input_params : dict
        The populated input parameters.
    abs_sessions : list of str
        Absolute paths to the selected session directories.
    normalized_selected_runs : dict
        The per-session run-name filter.

    Raises
    ------
    ValueError
        If validation fails (e.g., empty iterable, invalid directories, or a session outside base_dir).
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    # Validate base_dir
    if not isinstance(base_dir, str) or not base_dir:
        raise ValueError("base_dir must be a non-empty string")
    base_dir = str(Path(base_dir).resolve())
    if not Path(base_dir).is_dir():
        raise ValueError(f"base_dir does not exist or is not a directory: {base_dir}")

    # Validate selected_folders
    sessions = list(selected_folders or [])
    if not sessions:
        raise ValueError("selected_folders must be a non-empty iterable of session directories")
    abs_sessions = [str(Path(session).resolve()) for session in sessions]
    _validate_sessions_under_base_dir(abs_sessions=abs_sessions, base_dir=base_dir)

    # Headless build: construct the template rooted at base_dir
    template = build_homepage()

    # Ensure hooks/widgets exposed
    if not hasattr(template, "_hooks") or "getInputParameters" not in template._hooks:
        raise RuntimeError("savingInputParameters did not expose 'getInputParameters' hook")
    if not hasattr(template, "_widgets") or "files_1" not in template._widgets:
        raise RuntimeError("savingInputParameters did not expose 'files_1' widget")

    # Select folders and fetch input parameters
    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = abs_sessions
    input_params = template._hooks["getInputParameters"]()

    # Inject explicit NPM parameters
    input_params["npm_timestamp_column_name"] = npm_timestamp_column_name
    input_params["npm_time_unit"] = npm_time_unit
    input_params["npm_split_events"] = npm_split_events

    # Inject combine_data
    input_params["combine_data"] = combine_data

    # Inject the warm-up trim (bypasses the integer-only widget, so fractions are allowed)
    input_params["timeForLightsTurnOn"] = time_for_lights_turn_on

    # Inject z-score parameters
    input_params["zscore_method"] = zscore_method
    input_params["baselineWindowStart"] = baseline_window_start
    input_params["baselineWindowEnd"] = baseline_window_end

    # Inject isosbestic_control
    input_params["isosbestic_control"] = isosbestic_control

    # Inject control fitting method
    input_params["control_fit_method"] = control_fit_method

    # Inject the channel each control/signal pair is timed by
    input_params["pair_timestamps_channel"] = pair_timestamps_channel

    # Inject control fit window parameters
    input_params["controlFitWindowMode"] = control_fit_window_mode
    input_params["controlFitWindowStart"] = control_fit_window_start
    input_params["controlFitWindowEnd"] = control_fit_window_end

    # Inject photobleaching detrending
    input_params["photobleaching_detrend"] = photobleaching_detrend

    # Per-session output-directory subset filter — every session must have at least one run name.
    normalized_selected_runs = _normalize_selected_runs(selected_runs, abs_sessions)
    input_params["selected_runs"] = normalized_selected_runs

    # Whether each run is preprocessed with the card's values or its assigned parameters
    input_params["parameter_mode"] = parameter_mode

    return input_params, abs_sessions, normalized_selected_runs


def step3(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    npm_timestamp_column_name: str | None = None,
    npm_time_unit: str | None = None,
    npm_split_events: list[bool] | None = None,
    combine_data: bool = False,
    zscore_method: str = "standard z-score",
    baseline_window_start: int = 0,
    baseline_window_end: int = 0,
    isosbestic_control: bool = True,
    control_fit_method: Literal["IRWLS", "OLS"] = "IRWLS",
    pair_timestamps_channel: Literal["signal", "control"] = "signal",
    control_fit_window_mode: Literal["full trace", "baseline epoch"] = "full trace",
    control_fit_window_start: int = 0,
    control_fit_window_end: int = 0,
    photobleaching_detrend: bool = False,
    time_for_lights_turn_on: float = 1.0,
    selected_runs: dict[str, list[str]],
    parameter_mode: Literal["live", "assigned"] = "live",
) -> None:
    """
    Run pipeline Step 3 (Extract timestamps and signal) via the Panel-backed logic, headlessly.

    This builds the template headlessly (rooting the file selectors at
    ``base_dir``), sets the FileSelector to ``selected_folders``, retrieves
    the full input parameters via ``getInputParameters()``, and calls the
    Step 3 entry point ``run_preprocess_step(input_params)`` that the
    UI invokes on its background worker thread. No GUI is spawned.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    npm_timestamp_column_name : str | None
        Timestamp column to use in NPM files that offer more than one. None to use the first.
    npm_time_unit : str | None
        Unit of the NPM session's timestamps (e.g., 'seconds', 'milliseconds'), applied to every
        file in the folder. None defaults to seconds.
    npm_split_events : list[bool] | None
        List of booleans indicating whether to split events for NPM files, one per CSV file. None if not applicable.
    combine_data : bool
        Whether to enable data combining logic in Step 3.
    zscore_method : str
        Z-score computation method. One of ``'standard z-score'``, ``'baseline z-score'``,
        or ``'modified z-score'``. Defaults to ``'standard z-score'``.
    baseline_window_start : int
        Start of the baseline window in seconds. Only used when ``zscore_method`` is
        ``'baseline z-score'``. Defaults to 0.
    baseline_window_end : int
        End of the baseline window in seconds. Only used when ``zscore_method`` is
        ``'baseline z-score'``. Defaults to 0.
    isosbestic_control : bool
        Whether a separate isosbestic control channel is present. When ``False``, GuPPy
        synthesizes a control channel from the signal. Defaults to ``True``.
    control_fit_method : str
        Regression method for fitting the control channel to the signal. One of
        ``'IRWLS'`` (robust, down-weights outliers) or ``'OLS'`` (ordinary least
        squares). Defaults to ``'IRWLS'``.
    pair_timestamps_channel : str
        Which channel's sample times each control/signal pair is analyzed on: ``'signal'``
        (default) or ``'control'``. The longer channel is trimmed to the shorter.
    control_fit_window_mode : str
        Control-fit mode. ``'full trace'`` (default) re-fits within each artifact-removal
        chunk. ``'baseline epoch'`` estimates fit coefficients once from the fit window
        (isosbestic control only) and applies them across the whole trace.
    control_fit_window_start : int
        Fit-window start in seconds. Only used when ``control_fit_window_mode`` is
        ``'baseline epoch'``. Defaults to 0.
    control_fit_window_end : int
        Fit-window end in seconds. Only used when ``control_fit_window_mode`` is
        ``'baseline epoch'``. Defaults to 0.
    photobleaching_detrend : bool
        When True, fit an exponential trend to the dF/F after the control channel is
        subtracted and remove it. Defaults to False. Requires ``isosbestic_control=True``.
    time_for_lights_turn_on : float
        Seconds of warm-up discarded from the start of the recording. Defaults to 1.0.
        Accepts fractional values; the GUI widget is integer-only.
    parameter_mode : {"live", "assigned"}
        ``"live"`` (default) runs every selected run with the values above; ``"assigned"``
        runs each with the parameters assigned to it by :func:`assign_parameters`.
    Raises
    ------
    ValueError
        If validation fails (e.g., empty iterable, invalid directories, or a session outside base_dir).
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    input_params, _, _ = _build_preprocess_input_parameters(
        base_dir=base_dir,
        selected_folders=selected_folders,
        npm_timestamp_column_name=npm_timestamp_column_name,
        npm_time_unit=npm_time_unit,
        npm_split_events=npm_split_events,
        combine_data=combine_data,
        zscore_method=zscore_method,
        baseline_window_start=baseline_window_start,
        baseline_window_end=baseline_window_end,
        isosbestic_control=isosbestic_control,
        control_fit_method=control_fit_method,
        pair_timestamps_channel=pair_timestamps_channel,
        control_fit_window_mode=control_fit_window_mode,
        control_fit_window_start=control_fit_window_start,
        control_fit_window_end=control_fit_window_end,
        photobleaching_detrend=photobleaching_detrend,
        time_for_lights_turn_on=time_for_lights_turn_on,
        selected_runs=selected_runs,
        parameter_mode=parameter_mode,
    )

    # Call the Step 3 entry point the GUI runs
    run_preprocess_step(input_params)


def tonic_analysis(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    tonic_epochs: dict[str, pd.DataFrame],
    npm_timestamp_column_name: str | None = None,
    npm_time_unit: str | None = None,
    npm_split_events: list[bool] | None = None,
    combine_data: bool = False,
    selected_runs: dict[str, list[str]],
) -> None:
    """
    Run the optional Tonic Analysis step headlessly.

    Writes the per-recording-site epoch windows into every selected output directory and
    averages the Step-3 traces over them, exactly as the interactive page does when the
    user clicks Save. Requires Step 3 to have run.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    tonic_epochs : dict[str, pd.DataFrame]
        Mapping of recording-site name to an epoch-window DataFrame (columns ``label``,
        ``start``, ``end``) written as ``tonic_epochs_<recording_site>.csv``.
    selected_runs : dict[str, list[str]]
        Per-session output-directory subset filter.

    Raises
    ------
    ValueError
        If validation fails (e.g., empty iterable, invalid directories, or a session outside base_dir),
        or if an epoch window does not overlap its recording site's timespan.
    """
    input_params, abs_sessions, _ = _build_preprocess_input_parameters(
        base_dir=base_dir,
        selected_folders=selected_folders,
        npm_timestamp_column_name=npm_timestamp_column_name,
        npm_time_unit=npm_time_unit,
        npm_split_events=npm_split_events,
        combine_data=combine_data,
        zscore_method="standard z-score",
        baseline_window_start=0,
        baseline_window_end=0,
        isosbestic_control=True,
        control_fit_method="IRWLS",
        pair_timestamps_channel="signal",
        control_fit_window_mode="full trace",
        control_fit_window_start=0,
        control_fit_window_end=0,
        photobleaching_detrend=False,
        time_for_lights_turn_on=1.0,
        selected_runs=selected_runs,
    )

    for run_folder in resolve_run_folders(abs_sessions, input_params):
        site_traces = load_site_traces(run_folder)
        for recording_site, epochs in tonic_epochs.items():
            epochs.to_csv(Path(run_folder) / (f"tonic_epochs_{recording_site}.csv"), index=False)
            trace = site_traces[recording_site]
            write_tonic_to_hdf5(
                run_folder,
                compute_tonic_means(trace["y_zscore"], trace["y_dff"], trace["x"], epochs),
                recording_site,
            )


def select_artifact_windows(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    artifact_coords: dict[str, np.ndarray],
    artifact_removal_method: str = "replace with NaN",
    npm_timestamp_column_name: str | None = None,
    npm_time_unit: str | None = None,
    npm_split_events: list[bool] | None = None,
    combine_data: bool = False,
    zscore_method: str = "standard z-score",
    baseline_window_start: int = 0,
    baseline_window_end: int = 0,
    isosbestic_control: bool = True,
    control_fit_method: Literal["IRWLS", "OLS"] = "IRWLS",
    pair_timestamps_channel: Literal["signal", "control"] = "signal",
    control_fit_window_mode: Literal["full trace", "baseline epoch"] = "full trace",
    control_fit_window_start: int = 0,
    control_fit_window_end: int = 0,
    photobleaching_detrend: bool = False,
    time_for_lights_turn_on: float = 1.0,
    selected_runs: dict[str, list[str]],
) -> None:
    """
    Run the optional Select Artifact Windows step headlessly.

    Writes the keep-window coordinates into every selected output directory and records
    the removal method into each directory's ``GuPPyParamtersUsed.json``, exactly as the
    interactive page does when the user clicks Save.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    artifact_coords : dict[str, np.ndarray]
        Mapping of recording-site name to the keep-window coordinates array (shape
        ``(2M, 2)``, time in column 0) written as
        ``coordsForPreProcessing_<recording_site>.npy``.
    artifact_removal_method : str
        Removal method recorded for these runs; ``'concatenate'`` or ``'replace with NaN'``.
    selected_runs : dict[str, list[str]]
        Per-session output-directory subset filter.

    Raises
    ------
    ValueError
        If validation fails (e.g., empty iterable, invalid directories, or a session outside base_dir).
    """
    input_params, abs_sessions, normalized_selected_runs = _build_preprocess_input_parameters(
        base_dir=base_dir,
        selected_folders=selected_folders,
        npm_timestamp_column_name=npm_timestamp_column_name,
        npm_time_unit=npm_time_unit,
        npm_split_events=npm_split_events,
        combine_data=combine_data,
        zscore_method=zscore_method,
        baseline_window_start=baseline_window_start,
        baseline_window_end=baseline_window_end,
        isosbestic_control=isosbestic_control,
        control_fit_method=control_fit_method,
        pair_timestamps_channel=pair_timestamps_channel,
        control_fit_window_mode=control_fit_window_mode,
        control_fit_window_start=control_fit_window_start,
        control_fit_window_end=control_fit_window_end,
        photobleaching_detrend=photobleaching_detrend,
        time_for_lights_turn_on=time_for_lights_turn_on,
        selected_runs=selected_runs,
    )

    for run_folder in resolve_run_folders(abs_sessions, input_params):
        for recording_site, coords in artifact_coords.items():
            np.save(Path(run_folder) / (f"coordsForPreProcessing_{recording_site}.npy"), coords)

    save_parameters(inputParameters=input_params, artifacts_removal_method=artifact_removal_method)


def remove_artifacts(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    npm_timestamp_column_name: str | None = None,
    npm_time_unit: str | None = None,
    npm_split_events: list[bool] | None = None,
    combine_data: bool = False,
    zscore_method: str = "standard z-score",
    baseline_window_start: int = 0,
    baseline_window_end: int = 0,
    isosbestic_control: bool = True,
    control_fit_method: Literal["IRWLS", "OLS"] = "IRWLS",
    pair_timestamps_channel: Literal["signal", "control"] = "signal",
    control_fit_window_mode: Literal["full trace", "baseline epoch"] = "full trace",
    control_fit_window_start: int = 0,
    control_fit_window_end: int = 0,
    photobleaching_detrend: bool = False,
    time_for_lights_turn_on: float = 1.0,
    selected_runs: dict[str, list[str]],
) -> None:
    """
    Run the optional Remove Artifacts step headlessly.

    Re-runs timestamp correction and z-score against the windows saved by
    :func:`select_artifact_windows`, then excises the artifacts. The removal method is
    read from each run's recorded provenance.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    selected_runs : dict[str, list[str]]
        Per-session output-directory subset filter.

    Raises
    ------
    ValueError
        If validation fails, or if any selected run has no saved artifact windows.
    """
    input_params, _, _ = _build_preprocess_input_parameters(
        base_dir=base_dir,
        selected_folders=selected_folders,
        npm_timestamp_column_name=npm_timestamp_column_name,
        npm_time_unit=npm_time_unit,
        npm_split_events=npm_split_events,
        combine_data=combine_data,
        zscore_method=zscore_method,
        baseline_window_start=baseline_window_start,
        baseline_window_end=baseline_window_end,
        isosbestic_control=isosbestic_control,
        control_fit_method=control_fit_method,
        pair_timestamps_channel=pair_timestamps_channel,
        control_fit_window_mode=control_fit_window_mode,
        control_fit_window_start=control_fit_window_start,
        control_fit_window_end=control_fit_window_end,
        photobleaching_detrend=photobleaching_detrend,
        time_for_lights_turn_on=time_for_lights_turn_on,
        selected_runs=selected_runs,
    )

    run_remove_artifacts_step(input_params)


def step4(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    npm_timestamp_column_name: str | None = None,
    npm_time_unit: str | None = None,
    npm_split_events: list[bool] | None = None,
    combine_data: bool = False,
    compute_corr: bool = False,
    use_transients_as_events: bool = False,
    select_for_compute_psth: str = "z_score",
    select_for_transients: str = "z_score",
    transient_detection_method: str = "MAD threshold",
    transient_minimum_rise: float = 2.0,
    number_of_cores: int = 1,
    bin_psth_trials: int = 0,
    use_time_or_trials: str = "Time (min)",
    time_for_lights_turn_on: float = 1.0,
    auc_units: str = "samples",
    compute_binned_metrics: bool = False,
    binned_metrics_width: int = 120,
    compute_psth_significance: bool = False,
    psth_comparisons: Iterable[tuple[str, str]] = (),
    psth_significance_alpha: float = 0.05,
    psth_bootstrap_resamples: int = 1000,
    selected_runs: dict[str, list[str]],
    parameter_mode: Literal["live", "assigned"] = "live",
) -> None:
    """
    Run pipeline Step 4 (PSTH Computation) via the Panel-backed logic, headlessly.

    This builds the template headlessly (rooting the file selectors at
    ``base_dir``), sets the FileSelector to ``selected_folders``, retrieves
    the full input parameters via ``getInputParameters()``, and calls the
    Step 4 entry point ``run_psth_step(input_params)`` that the
    UI invokes on its background worker thread. No GUI is spawned.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    npm_timestamp_column_name : str | None
        Timestamp column to use in NPM files that offer more than one. None to use the first.
    npm_time_unit : str | None
        Unit of the NPM session's timestamps (e.g., 'seconds', 'milliseconds'), applied to every
        file in the folder. None defaults to seconds.
    npm_split_events : list[bool] | None
        List of booleans indicating whether to split events for NPM files, one per CSV file. None if not applicable.
    combine_data : bool
        Whether to enable combined-session processing mode in Step 4. Defaults to False.
    compute_corr : bool
        Whether to compute cross-correlation between signals. Defaults to False.
    use_transients_as_events : bool
        Whether to use each recording site's detected transients as its event timestamps.
        Defaults to False.
    select_for_compute_psth : str
        Signal type to use for PSTH computation. One of ``'z_score'``, ``'dff'``, or
        ``'Both'``. Defaults to ``'z_score'``.
    select_for_transients : str
        Signal type to use for transient detection. One of ``'z_score'``, ``'dff'``, or
        ``'Both'``. Defaults to ``'z_score'``.
    transient_detection_method : str
        How peaks qualify as transients: ``'MAD threshold'`` (the default) or ``'minimum rise'``.
    transient_minimum_rise : float
        Smallest rise above the preceding local minimum that counts as a transient, in the units
        of ``select_for_transients``. Only meaningful when ``transient_detection_method`` is
        ``'minimum rise'``. Defaults to 2.0.
    number_of_cores : int
        Number of worker processes for PSTH and transient computations. Defaults to ``1``
        (single-process) to avoid multiprocessing conflicts in test environments.
    bin_psth_trials : int
        Number of time minutes or trials to bin together for PSTH computation. ``0`` disables
        binning (the default). When positive, ``use_time_or_trials`` controls the interpretation.
    use_time_or_trials : str
        Whether ``bin_psth_trials`` is interpreted as a time window in minutes (``'Time (min)'``)
        or a number of trials (``'# of trials'``). Only meaningful when ``bin_psth_trials > 0``.
        Defaults to ``'Time (min)'``.
    time_for_lights_turn_on : float
        Seconds of warm-up discarded from the start of the recording. Must match the value
        passed to :func:`step3`. Defaults to 1.0.
    auc_units : str
        Integration spacing for the peak/AUC areas. ``'samples'`` (the default) integrates
        with one-sample spacing; ``'seconds'`` integrates against the PSTH time axis, giving
        areas in z-score (or ΔF/F) × seconds.
    compute_binned_metrics : bool
        Whether to divide the session into fixed-width time bins and write the per-bin mean
        z-score, mean ΔF/F and transient counts. Defaults to False.
    binned_metrics_width : int
        Width of those bins in seconds. Only meaningful when ``compute_binned_metrics`` is
        ``True``. Defaults to 120.
    parameter_mode : {"live", "assigned"}
        ``"live"`` (default) runs every selected run with the values above; ``"assigned"``
        runs each with the parameters assigned to it by :func:`assign_parameters`.

    Raises
    ------
    ValueError
        If validation fails (e.g., empty iterable, invalid directories, or a session outside base_dir).
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    # Validate base_dir
    if not isinstance(base_dir, str) or not base_dir:
        raise ValueError("base_dir must be a non-empty string")
    base_dir = str(Path(base_dir).resolve())
    if not Path(base_dir).is_dir():
        raise ValueError(f"base_dir does not exist or is not a directory: {base_dir}")

    # Validate selected_folders
    sessions = list(selected_folders or [])
    if not sessions:
        raise ValueError("selected_folders must be a non-empty iterable of session directories")
    abs_sessions = [str(Path(session).resolve()) for session in sessions]
    _validate_sessions_under_base_dir(abs_sessions=abs_sessions, base_dir=base_dir)

    # Headless build: construct the template rooted at base_dir
    template = build_homepage()

    # Ensure hooks/widgets exposed
    if not hasattr(template, "_hooks") or "getInputParameters" not in template._hooks:
        raise RuntimeError("savingInputParameters did not expose 'getInputParameters' hook")
    if not hasattr(template, "_widgets") or "files_1" not in template._widgets:
        raise RuntimeError("savingInputParameters did not expose 'files_1' widget")

    # Select folders and fetch input parameters
    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = abs_sessions
    input_params = template._hooks["getInputParameters"]()

    # Inject explicit NPM parameters
    input_params["npm_timestamp_column_name"] = npm_timestamp_column_name
    input_params["npm_time_unit"] = npm_time_unit
    input_params["npm_split_events"] = npm_split_events

    # Inject combine_data
    input_params["combine_data"] = combine_data

    # Inject the warm-up trim; must match the value used in step 3 so the PSTH anchor
    # lines up with the trimmed signal.
    input_params["timeForLightsTurnOn"] = time_for_lights_turn_on

    # Inject cross-correlation flag
    input_params["computeCorr"] = compute_corr

    # Inject the spontaneous-activity flag
    input_params["useTransientsAsEvents"] = use_transients_as_events

    # Per-session output-directory subset filter
    input_params["selected_runs"] = _normalize_selected_runs(selected_runs, abs_sessions)

    # Inject signal-type selection parameters
    input_params["selectForComputePsth"] = select_for_compute_psth
    input_params["selectForTransientsComputation"] = select_for_transients

    # Inject the transient detection method
    input_params["transient_detection_method"] = transient_detection_method
    input_params["transient_minimum_rise"] = transient_minimum_rise

    # Override parallelism — default 1 keeps tests single-process
    input_params["numberOfCores"] = number_of_cores

    # Inject PSTH binning parameters
    input_params["bin_psth_trials"] = bin_psth_trials
    input_params["use_time_or_trials"] = use_time_or_trials

    # Inject the peak/AUC integration spacing
    input_params["auc_units"] = auc_units

    # Inject the whole-session binned metrics parameters
    input_params["computeBinnedMetrics"] = compute_binned_metrics
    input_params["binnedMetricsWidth"] = binned_metrics_width

    # Inject the PSTH significance parameters
    input_params["computePsthSignificance"] = compute_psth_significance
    input_params["psthComparisonsA"] = [pair[0] for pair in psth_comparisons]
    input_params["psthComparisonsB"] = [pair[1] for pair in psth_comparisons]
    input_params["psthSignificanceAlpha"] = psth_significance_alpha
    input_params["psthBootstrapResamples"] = psth_bootstrap_resamples

    # Whether each run is computed with the card's values or its assigned parameters
    input_params["parameter_mode"] = parameter_mode

    # Call the Step 4 entry point the GUI runs: transients, then PSTH, session by session.
    run_psth_step(input_params)


def set_session_table_column(*, base_dir: str, column: str, values: dict[str, str]) -> None:
    """Fill in one column of the project's session table, as a user editing the table would.

    Creates the table when the project has none, adds rows for sessions it does not list yet, and
    adds the column when it is new, leaving every other row and column as it was.

    Parameters
    ----------
    base_dir : str
        Input root folder the session folders sit under.
    column : str
        Name of the user column to fill in.
    values : dict of str to str
        The column's value for each session folder.
    """
    base_dir = str(Path(base_dir).resolve())
    output_root_folder = default_output_root_folder(base_dir=base_dir)
    Path(output_root_folder).mkdir(parents=True, exist_ok=True)
    if Path(session_table_path(output_root_folder=output_root_folder)).exists():
        table = read_session_table(output_root_folder=output_root_folder)
    else:
        table = pd.DataFrame({SESSION_COLUMN: pd.Series([], dtype=str)})
    if column not in table.columns:
        table[column] = ""
    for session_folder, value in values.items():
        session = session_key(session_path=str(Path(session_folder).resolve()), input_root_folder=base_dir)
        if session not in set(table[SESSION_COLUMN]):
            new_row = pd.DataFrame({name: [""] for name in table.columns})
            new_row[SESSION_COLUMN] = session
            table = pd.concat([table, new_row], ignore_index=True)
        table.loc[table[SESSION_COLUMN] == session, column] = value
    write_session_table(output_root_folder=output_root_folder, table=table)


def group_analysis(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    selected_runs: dict[str, list[str]],
    group_by: list[str],
    unit_of_analysis: str = SESSION_UNIT,
    select_for_compute_psth: str = "z_score",
    select_for_transients: str = "z_score",
    use_transients_as_events: bool = False,
    compute_psth_significance: bool = False,
    psth_comparisons: Iterable[tuple[str, str]] = (),
    psth_significance_alpha: float = 0.05,
    psth_bootstrap_resamples: int = 1000,
) -> None:
    """Run the Group Analysis step headlessly, grouping the selected sessions by session-table columns.

    The project's session table must already exist in the output root folder and list every
    selected session. Each value of each ``group_by`` column among the selected sessions becomes a
    group at ``<output root>/groups/<column>/<value>_group``.

    Parameters
    ----------
    base_dir : str
        Input root folder the session folders sit under.
    selected_folders : iterable of str
        Session directories to group.
    selected_runs : dict of str to list of str
        Run names per session; each grouped session needs exactly one.
    group_by : list of str
        Session-table columns the sessions are grouped by, or ``"run name"``. Chosen in the homepage's
        Significance Testing section.
    unit_of_analysis : str
        ``"Session"``, which keeps each session as its own unit, or the session-table column whose values each
        group's runs are averaged into before the group mean and error. Chosen in the homepage's Significance
        Testing section.
    select_for_compute_psth : str
        Which PSTH metric to average: ``"z_score"``, ``"dff"`` or ``"Both"``.
    select_for_transients : str
        Which metric's transient results to combine.
    use_transients_as_events : bool
        Whether transient trains stand in for external event TTLs.
    """
    base_dir = str(Path(base_dir).resolve())
    abs_sessions = [str(Path(session).resolve()) for session in selected_folders]
    _validate_sessions_under_base_dir(abs_sessions=abs_sessions, base_dir=base_dir)

    template = build_homepage()
    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = abs_sessions
    template._widgets["group_by"].value = list(group_by)
    template._widgets["unit_of_analysis"].value = unit_of_analysis
    input_params = template._hooks["getInputParameters"]()

    input_params["selected_runs"] = _normalize_selected_runs(selected_runs, abs_sessions)
    input_params["selectForComputePsth"] = select_for_compute_psth
    input_params["selectForTransientsComputation"] = select_for_transients
    input_params["useTransientsAsEvents"] = use_transients_as_events
    input_params["computePsthSignificance"] = compute_psth_significance
    input_params["psthComparisonsA"] = [pair[0] for pair in psth_comparisons]
    input_params["psthComparisonsB"] = [pair[1] for pair in psth_comparisons]
    input_params["psthSignificanceAlpha"] = psth_significance_alpha
    input_params["psthBootstrapResamples"] = psth_bootstrap_resamples

    run_group_analysis_step(input_params)


def run_steps_2_to_4(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    selected_runs: dict[str, list[str]],
    number_of_cores: int = 1,
    parameter_mode: Literal["live", "assigned"] = "live",
) -> None:
    """Run Steps 2–4 on every selected run headlessly, as the sidebar's button does.

    Every analysis parameter comes from the homepage form's defaults, or in assigned mode from each
    run's ``GuPPyAssignedParameters.json``, exactly as in the app.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders`` must reside
        somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    selected_runs : dict of str to list of str
        The run names selected for each session.
    number_of_cores : int
        Number of worker processes. Defaults to ``1`` (single-process) to avoid multiprocessing
        conflicts in test environments.
    parameter_mode : {"live", "assigned"}
        ``"live"`` (the default) runs every run with the card's values; ``"assigned"`` runs each
        run with the parameters assigned to it.
    """
    base_dir = str(Path(base_dir).resolve())
    abs_sessions = [str(Path(session).resolve()) for session in selected_folders]
    _validate_sessions_under_base_dir(abs_sessions=abs_sessions, base_dir=base_dir)

    template = build_homepage()
    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = abs_sessions
    input_params = template._hooks["getInputParameters"]()

    input_params["numberOfCores"] = number_of_cores
    input_params["selected_runs"] = _normalize_selected_runs(selected_runs, abs_sessions)
    input_params["curr_dir"] = str(Path.cwd())
    input_params["parameter_mode"] = parameter_mode

    run_steps_2_to_4_worker(input_params)


def step5(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    npm_timestamp_column_name: str | None = None,
    npm_time_unit: str | None = None,
    npm_split_events: list[bool] | None = None,
    use_transients_as_events: bool = False,
    select_for_transients: str = "z_score",
    group_by: Iterable[str] = (),
    selected_runs: dict[str, list[str]],
) -> VisualizationPage:
    """
    Run pipeline Step 5 (Visualize Results) via the Panel-backed logic, headlessly.

    This builds the template headlessly (rooting the file selectors at
    ``base_dir``), sets the FileSelector to ``selected_folders``, retrieves
    the full input parameters via ``getInputParameters()``, and calls
    ``visualizeResults(input_params)``. No GUI is spawned.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    npm_timestamp_column_name : str | None
        Timestamp column to use in NPM files that offer more than one. None to use the first.
    npm_time_unit : str | None
        Unit of the NPM session's timestamps (e.g., 'seconds', 'milliseconds'), applied to every
        file in the folder. None defaults to seconds.
    npm_split_events : list[bool] | None
        List of booleans indicating whether to split events for NPM files. None if not applicable.
    use_transients_as_events : bool
        Whether step 4 used each recording site's detected transients as its event
        timestamps; must match the value step 4 ran with. Defaults to False.
    select_for_transients : str
        Metric the transient detector ran on in step 4; must match the value step 4 ran
        with. One of ``'z_score'``, ``'dff'`` or ``'Both'``. Defaults to ``'z_score'``.
    group_by : iterable of str
        Session-table columns whose groups to visualize alongside the selected session runs,
        chosen in the homepage's Significance Testing section. Defaults to none (no groups).

    Returns
    -------
    VisualizationPage
        The page step 5 offers, whose Output Folder dropdown switches the dashboard shown.

    Raises
    ------
    ValueError
        If validation fails (e.g., empty iterable, invalid directories, or a session outside base_dir).
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    # Validate base_dir
    if not isinstance(base_dir, str) or not base_dir:
        raise ValueError("base_dir must be a non-empty string")
    base_dir = str(Path(base_dir).resolve())
    if not Path(base_dir).is_dir():
        raise ValueError(f"base_dir does not exist or is not a directory: {base_dir}")

    # Validate selected_folders
    sessions = list(selected_folders or [])
    if not sessions:
        raise ValueError("selected_folders must be a non-empty iterable of session directories")
    abs_sessions = [str(Path(session).resolve()) for session in sessions]
    _validate_sessions_under_base_dir(abs_sessions=abs_sessions, base_dir=base_dir)

    # Headless build: construct the template rooted at base_dir
    template = build_homepage()

    # Ensure hooks/widgets exposed
    if not hasattr(template, "_hooks") or "getInputParameters" not in template._hooks:
        raise RuntimeError("savingInputParameters did not expose 'getInputParameters' hook")
    if not hasattr(template, "_widgets") or "files_1" not in template._widgets:
        raise RuntimeError("savingInputParameters did not expose 'files_1' widget")

    # Select folders and fetch input parameters
    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = abs_sessions
    template._widgets["group_by"].value = list(group_by)
    input_params = template._hooks["getInputParameters"]()

    # Inject explicit NPM parameters
    input_params["npm_timestamp_column_name"] = npm_timestamp_column_name
    input_params["npm_time_unit"] = npm_time_unit
    input_params["npm_split_events"] = npm_split_events

    # Inject visualization signal-type selection

    # Inject the spontaneous-activity flag, which decides whether the transient event
    # PSTHs step 4 computed are offered in the dashboard
    input_params["useTransientsAsEvents"] = use_transients_as_events
    input_params["selectForTransientsComputation"] = select_for_transients

    # Per-session output-directory subset filter
    input_params["selected_runs"] = _normalize_selected_runs(selected_runs, abs_sessions)

    # Call the underlying Step 5 worker directly, as the GUI does
    return visualizeResults(input_params)


def _build_headless_input_parameters(
    *, base_dir: str, selected_folders: Iterable[str]
) -> tuple[dict[str, object], list[str]]:
    """Validate the folder selection and return the input parameters a headless step runs with.

    Mirrors the production call chain: build the homepage rooted at ``base_dir``,
    select the sessions, then read the parameters back off the form.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.

    Returns
    -------
    input_params : dict
        The full pipeline input parameters, ready for per-step injection.
    abs_sessions : list of str
        The selected session paths, made absolute.

    Raises
    ------
    ValueError
        If ``base_dir`` or any selected folder is missing, or a session's parent is not ``base_dir``.
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    if not isinstance(base_dir, str) or not base_dir:
        raise ValueError("base_dir must be a non-empty string")
    base_dir = str(Path(base_dir).resolve())
    if not Path(base_dir).is_dir():
        raise ValueError(f"base_dir does not exist or is not a directory: {base_dir}")

    sessions = list(selected_folders or [])
    if not sessions:
        raise ValueError("selected_folders must be a non-empty iterable of session directories")
    abs_sessions = [str(Path(session).resolve()) for session in sessions]
    _validate_sessions_under_base_dir(abs_sessions=abs_sessions, base_dir=base_dir)

    template = build_homepage()

    if not hasattr(template, "_hooks") or "getInputParameters" not in template._hooks:
        raise RuntimeError("savingInputParameters did not expose 'getInputParameters' hook")
    if not hasattr(template, "_widgets") or "files_1" not in template._widgets:
        raise RuntimeError("savingInputParameters did not expose 'files_1' widget")

    _point_form_at_output_directory(template=template, base_dir=base_dir)
    template._widgets["files_1"].value = abs_sessions
    return template._hooks["getInputParameters"](), abs_sessions


def step6(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    combine_data: bool = False,
    selected_runs: dict[str, list[str]],
) -> None:
    """
    Run pipeline Step 6 (Input Metadata) via the Panel-backed logic, headlessly.

    Builds the one metadata page for every selected session that needs it, without serving it.
    Sessions GuPPy processed out of an NWB file are left out, as in the GUI.

    Because nothing is served, this writes no ``nwb_metadata.yaml``; it exercises the page
    construction and the session-source resolution. Tests that need a saved metadata file should
    build one with :func:`guppy.utils.nwb_metadata.build_metadata_dict` and write it to
    :func:`guppy.orchestration.metadata.metadata_yaml_path` with :func:`guppy.utils.nwb_metadata.dump_yaml`.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    combine_data : bool
        The pipeline's ``combine_data`` setting. Step 6 refuses ``True``. Defaults to ``False``.
    selected_runs : dict of {str: list of str}
        Per-session output-directory subset filter, one entry per selected session.

    Raises
    ------
    ValueError
        If validation fails, if ``combine_data`` is ``True``, or if a session's source
        cannot be resolved.
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    input_params, abs_sessions = _build_headless_input_parameters(base_dir=base_dir, selected_folders=selected_folders)
    input_params["combine_data"] = combine_data
    input_params["selected_runs"] = _normalize_selected_runs(selected_runs, abs_sessions)

    # Build the page the GUI would serve, without serving it
    with page_links.collect():
        orchestrate_metadata_page(input_params)


def step7(
    *,
    base_dir: str,
    selected_folders: Iterable[str],
    combine_data: bool = False,
    selected_runs: dict[str, list[str]],
) -> None:
    """
    Run pipeline Step 7 (Export to NWB) via the Panel-backed logic, headlessly.

    Writes one ``.nwb`` file per selected ``(session, run)`` into that run's output directory,
    picking up the project's ``nwb_metadata.yaml`` from the output root folder when one is present.

    One failed session is skipped without aborting the rest of the batch, matching the GUI. Since
    no progress channel is bound headlessly, those failures are reported only through the log --
    callers that need to assert on them should bind a ``StepProgress`` first.

    Parameters
    ----------
    base_dir : str
        Root directory used to initialize the FileSelector. All ``selected_folders``
        must reside somewhere under this path.
    selected_folders : Iterable[str]
        Absolute paths to the session directories to process.
    combine_data : bool
        The pipeline's ``combine_data`` setting. Step 7 refuses ``True``. Defaults to ``False``.
    selected_runs : dict of {str: list of str}
        Per-session output-directory subset filter, one entry per selected session.

    Raises
    ------
    ValueError
        If validation fails, if ``combine_data`` is ``True``, or if a selected run was
        processed with the unsupported ``concatenate`` artifact-removal method.
    RuntimeError
        If the template does not expose the required testing hooks/widgets.
    """
    input_params, abs_sessions = _build_headless_input_parameters(base_dir=base_dir, selected_folders=selected_folders)
    input_params["combine_data"] = combine_data
    input_params["selected_runs"] = _normalize_selected_runs(selected_runs, abs_sessions)

    # Call the underlying Step 7 worker directly, as the GUI does
    orchestrate_export_nwb(input_params)
