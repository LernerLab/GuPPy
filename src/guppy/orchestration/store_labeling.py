import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path

import holoviews as hv  # noqa: F401
import numpy as np
import panel as pn

from guppy.extractors import (
    CsvRecordingExtractor,
    DandiNwbRecordingExtractor,
    DoricRecordingExtractor,
    NpmRecordingExtractor,
    NwbRecordingExtractor,
    PyPhotometryRecordingExtractor,
    TdtRecordingExtractor,
    detect_acquisition_formats,
)
from guppy.extractors.npm_recording_extractor import (
    DEFAULT_NUM_CHANNELS,
    DEFAULT_TIME_UNIT,
)
from guppy.frontend.store_labeling_instructions import (
    StoreLabelingInstructions,
    StoreLabelingInstructionsNPM,
)
from guppy.frontend.store_labeling_selector import StoreLabelingSelector
from guppy.utils import page_links
from guppy.utils.completed_steps import record_step_completion
from guppy.utils.stores_list import write_stores_list
from guppy.utils.utils import (
    NPM_PARAM_KEYS,
    discover_run_folders,
    parse_run_name,
    run_folder_for_run,
    validate_run_name,
    write_npm_params,
)

pn.extension()

logger = logging.getLogger(__name__)


def store_label_cache_path() -> Path:
    """Path of the cache remembering which store labels each raw store id was given.

    The Label Stores page reads it to pre-fill a store id it has seen before. Resolved
    on each call rather than at import so ``Path.home()`` is looked up when it is used.
    """
    return Path.home() / ".storesList.json"


def show_dir(
    filepath: str,
    run_name: str | None = None,
    *,
    output_root_folder: str,
    input_root_folder: str,
) -> str:
    """Return the path of an output directory without creating it.

    Parameters
    ----------
    filepath : str
        Path to the session folder.
    run_name : str or None, optional
        Explicit run-name suffix.  When ``None`` (the default) the next
        available integer is used.
    output_root_folder : str
        Folder the mirrored output tree is written into.
    input_root_folder : str
        Folder the session folders are selected inside.

    Returns
    -------
    str
        Path of the run folder.  When ``run_name`` is ``None`` the run name is the
        lowest integer the session is not already using.
    """
    if run_name is not None:
        validate_run_name(run_name)
        return run_folder_for_run(
            filepath, run_name, output_root_folder=output_root_folder, input_root_folder=input_root_folder
        )

    # Compare run names rather than paths: a run folder carrying the pre-2.0.0-beta4 name
    # occupies its run name just as much as one carrying the current name, and handing both
    # the name "1" would put two runs called "1" in one session.
    taken = {
        parse_run_name(run_folder)
        for run_folder in discover_run_folders(
            filepath, output_root_folder=output_root_folder, input_root_folder=input_root_folder
        )
    }
    i = 1
    while str(i) in taken:
        i += 1
    return run_folder_for_run(
        filepath, str(i), output_root_folder=output_root_folder, input_root_folder=input_root_folder
    )


def _fetchValues(
    text: object,
    store_ids: list,
    store_id_dropdowns: dict,
    store_id_textboxes: dict,
    store_id_control_refs: dict,
    store_labeling_config: dict,
    isosbestic_control: bool = False,
) -> str:
    if not store_id_dropdowns or not len(store_ids) > 0:
        return "####Alert !! \n No store_ids selected."

    dropdown_keys = list(store_id_dropdowns.keys())

    # First pass: resolve each signal row's name. The name is entered only on the
    # signal row and is the recording-site name; a control inherits it by reference, so the
    # two can never be mismatched and underscores in the name are preserved.
    signal_key_to_name = {}
    for key in dropdown_keys:
        if store_id_dropdowns[key].value == "signal":
            signal_key_to_name[key] = store_id_textboxes[key].value or ""

    store_labels = []
    signal_names = []
    signals_with_control = set()
    for key in dropdown_keys:
        dropdown_value = store_id_dropdowns[key].value
        if dropdown_value == "signal":
            name = store_id_textboxes[key].value or ""
            if not name:
                return "####Alert !! \n One of the text box entry is empty."
            if len(name.split()) > 1:
                return "####Alert !! \n Whitespace is not allowed in the text box entry."
            store_labels.append(f"signal_{name}")
            signal_names.append(name)
        elif dropdown_value == "control":
            signal_key = store_id_control_refs[key].value
            if not signal_key:
                return (
                    "####Alert !! \n Every control must be assigned to a signal. "
                    "Select the signal each control belongs to."
                )
            signal_name = signal_key_to_name.get(signal_key, "")
            store_labels.append(f"control_{signal_name}")
            signals_with_control.add(signal_name)
        elif dropdown_value == "event TTLs":
            name = store_id_textboxes[key].value or ""
            if not name:
                return "####Alert !! \n One of the text box entry is empty."
            if len(name.split()) > 1:
                return "####Alert !! \n Whitespace is not allowed in the text box entry."
            store_labels.append(name)
        elif dropdown_value == "behavioral covariate":
            name = store_id_textboxes[key].value or ""
            if not name:
                return "####Alert !! \n One of the text box entry is empty."
            if len(name.split()) > 1:
                return "####Alert !! \n Whitespace is not allowed in the text box entry."
            store_labels.append(f"covariate_{name}")
        else:
            store_labels.append(dropdown_value)

    # Validation: signal names are the pair keys and must be unique.
    duplicate_signals = sorted({name for name in signal_names if signal_names.count(name) > 1})
    if duplicate_signals:
        return "####Alert !! \n Duplicate signal name(s): {}. " "Each signal must have a unique name.".format(
            ", ".join(duplicate_signals)
        )

    # Validation: reject duplicate store_labels (e.g. two controls assigned to the same signal).
    seen = set()
    duplicates = []
    for name in store_labels:
        if name and name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        return (
            "####Alert !! \n Duplicate name(s) in store_labels: {}. "
            "Each name (e.g. 'signal_DMS', 'lever_press') must be unique.".format(", ".join(duplicates))
        )

    # Validation: when isosbestic control is enabled, every signal must have a control
    # assigned to it. Skipped when isosbestic_control is False (signal-only is valid then).
    if isosbestic_control:
        signals_without_control = sorted(set(signal_names) - signals_with_control)
        if signals_without_control:
            return (
                "####Alert !! \n Isosbestic control is enabled but these signals have no control "
                "assigned: {}. Assign a control to each signal, or disable the isosbestic control "
                "parameter to synthesize a control from each signal instead.".format(", ".join(signals_without_control))
            )

    store_labeling_config["store_ids"] = text.value
    store_labeling_config["store_labels"] = store_labels
    return "#### No alerts !!"


def _npm_params_to_persist(inputParameters: dict[str, object]) -> dict[str, object]:
    """Snapshot the NPM decomposition parameters as the extractor will apply them.

    The timestamp unit is recorded resolved rather than left unset, so
    ``.npm_params.json`` always states the unit the run was read with.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters.

    Returns
    -------
    dict
        The NPM parameters (keys in :data:`NPM_PARAM_KEYS`) to persist.
    """
    npm_params = {key: inputParameters.get(key) for key in NPM_PARAM_KEYS}
    if npm_params["npm_time_unit"] is None:
        npm_params["npm_time_unit"] = DEFAULT_TIME_UNIT
    return npm_params


def _save(
    *,
    store_labeling_config: dict,
    select_location: str,
    overwrite_mode: str,
    npm_params: dict[str, object] | None = None,
) -> str:
    store_ids_array = np.asarray(store_labeling_config["store_ids"])
    store_labels_array = np.asarray(store_labeling_config["store_labels"])

    empty_indices = np.where(store_labels_array == "")[0].tolist()
    if empty_indices:
        detail = (
            f"Empty string in the list store_labels at index {empty_indices[0]} "
            f"(store_id {store_ids_array[empty_indices[0]]!r})."
            if len(empty_indices) == 1
            else (
                f"Empty strings in the list store_labels at {len(empty_indices)} indices: "
                f"{empty_indices} (store_ids {[str(store_ids_array[i]) for i in empty_indices]})."
            )
        )
        alert_message = f"#### Alert !! \n {detail} Provide a store label for each store_id."
        logger.error(detail)
        return alert_message

    if store_ids_array.shape[0] != store_labels_array.shape[0]:
        detail = (
            f"Length of list store_ids ({store_ids_array.shape[0]}) and store_labels "
            f"({store_labels_array.shape[0]}) "
            "is not equal; each store_id must be paired with exactly one store label."
        )
        alert_message = f"#### Alert !! \n {detail}"
        logger.error(detail)
        return alert_message

    if not store_label_cache_path().exists():
        store_id_to_store_labels = dict()

        for i in range(store_ids_array.shape[0]):
            if store_ids_array[i] in store_id_to_store_labels:
                store_id_to_store_labels[store_ids_array[i]].append(store_labels_array[i])
                store_id_to_store_labels[store_ids_array[i]] = list(set(store_id_to_store_labels[store_ids_array[i]]))
            else:
                store_id_to_store_labels[store_ids_array[i]] = [store_labels_array[i]]

        with store_label_cache_path().open("w") as cache_file:
            json.dump(store_id_to_store_labels, cache_file, indent=4)
    else:
        with store_label_cache_path().open() as cache_file:
            store_id_to_store_labels = json.load(cache_file)

        for i in range(store_ids_array.shape[0]):
            if store_ids_array[i] in store_id_to_store_labels:
                store_id_to_store_labels[store_ids_array[i]].append(store_labels_array[i])
                store_id_to_store_labels[store_ids_array[i]] = list(set(store_id_to_store_labels[store_ids_array[i]]))
            else:
                store_id_to_store_labels[store_ids_array[i]] = [store_labels_array[i]]

        with store_label_cache_path().open("w") as cache_file:
            json.dump(store_id_to_store_labels, cache_file, indent=4)

    store_array = np.asarray([store_ids_array, store_labels_array])
    logger.info(store_array)
    if Path(select_location).exists():
        if overwrite_mode != "over_write_file":
            detail = (
                f"Output directory already exists: {select_location!r}. "
                "Choose a different run name or select over_write_file to replace it."
            )
            logger.error(detail)
            return f"#### Alert !! \n {detail}"
        # Overwrite mode: clear all derived data from the previous run before saving the new store_array.
        shutil.rmtree(select_location)
        logger.info("Cleared output directory for overwrite: %s", select_location)
    Path(select_location).mkdir(parents=True)

    write_stores_list(run_folder=select_location, store_array=store_array)
    if npm_params is not None:
        write_npm_params(run_folder=select_location, npm_params=npm_params)
    record_step_completion(folders=[select_location], step="label_stores")
    logger.info("Storeslist file saved at %s", select_location)
    logger.info("Storeslist : \n%s", store_array)
    return "#### No alerts !!"


def save_store_labels_to_sessions(
    *,
    store_labeling_config: dict,
    run_name: str,
    overwrite_mode: str,
    store_ids_by_session: dict[str, list[str] | None],
    output_root_folder: str,
    input_root_folder: str,
) -> tuple[list[str], dict[str, str]]:
    """Save one store labeling to the same run name in several sessions.

    A session is saved to only when it holds every store id the labeling names.

    Parameters
    ----------
    store_labeling_config : dict
        The labeling to save, with ``"store_ids"`` and ``"store_labels"`` lists.
    run_name : str
        Run name of the run folder written in each session.
    overwrite_mode : {"create_new_file", "over_write_file"}
        Whether an existing run folder of that name is skipped or replaced.
    store_ids_by_session : dict of {str: list of str or None}
        Each target session's discovered store ids, or ``None`` for an NPM session, whose
        store ids depend on the NPM configuration confirmed on its own page.
    output_root_folder : str
        Folder the mirrored output tree is written into.
    input_root_folder : str
        Folder the session folders are selected inside.

    Returns
    -------
    saved_run_folders : list of str
        Run folders written, one per session saved to.
    skipped_sessions : dict of {str: str}
        Each session not saved to, mapped to the reason.
    """
    configured_store_ids = set(store_labeling_config["store_ids"])
    saved_run_folders = []
    skipped_sessions = {}
    for session_folder, store_ids in store_ids_by_session.items():
        if store_ids is None:
            skipped_sessions[session_folder] = (
                "its store ids depend on its NPM configuration, so label it on its own page."
            )
            continue
        missing_store_ids = sorted(configured_store_ids - set(store_ids))
        if missing_store_ids:
            skipped_sessions[session_folder] = f"it has no store id(s) {missing_store_ids}."
            continue
        run_folder = run_folder_for_run(
            session_folder, run_name, output_root_folder=output_root_folder, input_root_folder=input_root_folder
        )
        alert_message = _save(
            store_labeling_config=store_labeling_config,
            select_location=run_folder,
            overwrite_mode=overwrite_mode,
        )
        if alert_message != "#### No alerts !!":
            skipped_sessions[session_folder] = alert_message.removeprefix("#### Alert !! \n ")
            continue
        saved_run_folders.append(run_folder)
    return saved_run_folders, skipped_sessions


def build_store_labeling_template(
    events: list[str],
    flags: list[str],
    folder_path: str,
    isosbestic_control: bool = False,
    *,
    inputParameters: dict[str, object] | None = None,
    npm_interactive: dict[str, object] | None = None,
    on_saved: Callable[[], None] | None = None,
    store_ids_by_other_session: dict[str, list[str] | None] | None = None,
) -> pn.template.BootstrapTemplate:
    """Build and return the Label Stores Panel template without serving it.

    Parameters
    ----------
    events : list of str
        store_id strings discovered from the data acquisition files. Empty for
        interactive NPM sessions, which populate the selector after the user
        confirms the NPM configuration.
    flags : list of str
        Feature flags (e.g. ``"data_np_v2"``) from the discovered formats.
    folder_path : str
        Absolute path to the session directory.
    isosbestic_control : bool, optional
        Whether isosbestic-control naming applies. Default is False.
    inputParameters : dict, optional
        Full pipeline input parameters. Supplies ``output_root_folder`` and
        ``input_root_folder``, and is
        required for interactive NPM sessions so the confirm callback can decompose
        the session and persist the choices.
    npm_interactive : dict, optional
        NPM configuration-form probe data (``multiple_event_ttls``,
        ``timestamp_column_options``). When set, the NPM configuration form is
        rendered and NPM discovery/previews are deferred to its confirm
        callback.
    on_saved : callable, optional
        Called with no arguments after each successful Save.
    store_ids_by_other_session : dict of {str: list of str or None}, optional
        The other selected sessions and their discovered store ids (``None`` for an NPM
        session). When non-empty, the page offers to save its store labels to all of them.

    Returns
    -------
    pn.template.BootstrapTemplate
        Fully configured Panel template ready to be served.
    """
    allnames = events
    output_root_folder = inputParameters["output_root_folder"]
    input_root_folder = inputParameters["input_root_folder"]

    template = pn.template.BootstrapTemplate(title=f"Label Stores - {Path(folder_path).name}")

    if npm_interactive is not None:
        store_labeling_instructions = StoreLabelingInstructionsNPM(
            folder_path=folder_path,
            channel_previews={},
            multiple_event_ttls=npm_interactive["multiple_event_ttls"],
            timestamp_column_options=npm_interactive["timestamp_column_options"],
        )
    else:
        store_labeling_instructions = StoreLabelingInstructions(folder_path=folder_path)
    store_labeling_selector = StoreLabelingSelector(allnames=allnames)

    # ------------------------------------------------------------------------------------------------------------------
    # onclick closure functions
    # on switching between creating a new run and overwriting one, following function is executed
    def overwrite_button_actions(event: object) -> None:
        if event.new == "over_write_file":
            options = discover_run_folders(
                folder_path, output_root_folder=output_root_folder, input_root_folder=input_root_folder
            )
            store_labeling_selector.set_select_location_options(options=options)
        else:
            run_name = store_labeling_selector.get_run_name()
            options = [
                show_dir(
                    folder_path,
                    run_name=run_name or None,
                    output_root_folder=output_root_folder,
                    input_root_folder=input_root_folder,
                )
            ]
            store_labeling_selector.set_select_location_options(options=options)

    def run_name_input_changed(event: object) -> None:
        if store_labeling_selector.get_overwrite_mode() != "create_new_file":
            return
        run_name = event.new or None
        try:
            options = [
                show_dir(
                    folder_path,
                    run_name=run_name,
                    output_root_folder=output_root_folder,
                    input_root_folder=input_root_folder,
                )
            ]
        except ValueError as exc:
            store_labeling_selector.set_alert_message(f"####Alert !! \n {exc}")
            return
        store_labeling_selector.set_select_location_options(options=options)
        store_labeling_selector.set_alert_message("#### No alerts !!")

    def fetchValues(event: object) -> None:
        store_labeling_config = dict()
        alert_message = _fetchValues(
            text=store_labeling_selector.text,
            store_ids=store_labeling_selector.store_ids,
            store_id_dropdowns=store_labeling_selector.store_id_dropdowns,
            store_id_textboxes=store_labeling_selector.store_id_textboxes,
            store_id_control_refs=store_labeling_selector.store_id_control_refs,
            store_labeling_config=store_labeling_config,
            isosbestic_control=isosbestic_control,
        )
        store_labeling_selector.set_alert_message(alert_message)
        store_labeling_selector.set_literal_input_2(store_labeling_config=store_labeling_config)

    # on clicking 'Select Stores' button, following function is executed
    def update_values(event: object) -> None:
        take_widgets = store_labeling_selector.get_take_widgets()
        expanded_store_ids = []
        for i in range(len(take_widgets[1])):
            for _ in range(take_widgets[1][i]):
                expanded_store_ids.append(take_widgets[0][i])
        if len(expanded_store_ids) > 0:
            store_ids = store_labeling_selector.get_cross_selector() + expanded_store_ids
        else:
            store_ids = store_labeling_selector.get_cross_selector()
        store_labeling_selector.store_ids = store_ids
        store_labeling_selector.set_change_widgets(store_ids)

        store_id_to_store_labels = dict()
        if store_label_cache_path().exists():
            with store_label_cache_path().open() as f:
                store_id_to_store_labels = json.load(f)

        store_labeling_selector.configure_store_ids(store_id_to_store_labels=store_id_to_store_labels)

    # on clicking save button, following function is executed
    def save_button(event: object = None) -> None:
        store_labeling_config = store_labeling_selector.get_literal_input_2()
        select_location = store_labeling_selector.get_select_location()
        # Read the NPM choices at save time so the values confirmed on the page
        # (not any build-time snapshot) are persisted next to storesList.csv.
        is_npm = npm_interactive is not None or "data_np_v2" in flags or "data_np" in flags or "event_np" in flags
        npm_params = _npm_params_to_persist(inputParameters) if is_npm else None
        alert_message = _save(
            store_labeling_config=store_labeling_config,
            select_location=select_location,
            overwrite_mode=store_labeling_selector.get_overwrite_mode(),
            npm_params=npm_params,
        )
        store_labeling_selector.set_alert_message(alert_message)
        if alert_message != "#### No alerts !!":
            store_labeling_selector.hide_saved_message()
            return
        store_labeling_selector.show_saved_message(f"Saved the store labels to <b>{select_location}</b>.")
        if on_saved is not None:
            on_saved()

    # on clicking 'Save to All Selected Sessions', following function is executed
    def save_to_all_sessions_button(event: object = None) -> None:
        save_button()
        if store_labeling_selector.alert.object != "#### No alerts !!":
            return
        select_location = store_labeling_selector.get_select_location()
        saved_run_folders, skipped_sessions = save_store_labels_to_sessions(
            store_labeling_config=store_labeling_selector.get_literal_input_2(),
            run_name=parse_run_name(select_location),
            overwrite_mode=store_labeling_selector.get_overwrite_mode(),
            store_ids_by_session=store_ids_by_other_session,
            output_root_folder=output_root_folder,
            input_root_folder=input_root_folder,
        )
        saved_locations = "".join(f"<br>{run_folder}" for run_folder in [select_location, *saved_run_folders])
        store_labeling_selector.show_saved_message(
            f"Saved the store labels to {1 + len(saved_run_folders)} session(s):{saved_locations}"
        )
        if skipped_sessions:
            skipped_lines = "\n".join(
                f"- {Path(session_folder).name}: {reason}" for session_folder, reason in skipped_sessions.items()
            )
            store_labeling_selector.set_alert_message(
                f"#### Alert !! \n Could not save to {len(skipped_sessions)} session(s):\n{skipped_lines}"
            )
        if saved_run_folders and on_saved is not None:
            on_saved()

    # on clicking the NPM "Confirm NPM Configuration" button, following function is executed
    def confirm_npm_configuration(event: object = None) -> None:
        npm_time_unit, npm_timestamp_column_name = store_labeling_instructions.get_timestamp_configuration()

        inputParameters["npm_split_events"] = store_labeling_instructions.get_npm_split_events()
        inputParameters["npm_time_unit"] = npm_time_unit
        inputParameters["npm_timestamp_column_name"] = npm_timestamp_column_name

        inputParameters["noChannels"] = store_labeling_instructions.get_number_of_channels()

        num_ch = inputParameters["noChannels"]
        events, _ = NpmRecordingExtractor.discover_events_and_flags(
            folder_path=folder_path, num_ch=num_ch, inputParameters=inputParameters
        )
        # Keep the non-NPM events discovered at build time selectable alongside the
        # freshly discovered NPM events (mixed-modality sessions).
        merged_events = [*events, *(name for name in allnames if name not in events)]
        store_labeling_selector.set_events(events=merged_events)
        channel_previews = _compute_npm_channel_previews(inputParameters, folder_path)
        store_labeling_instructions.set_channel_previews(channel_previews=channel_previews)
        store_labeling_selector.set_alert_message("#### No alerts !!")

    # ------------------------------------------------------------------------------------------------------------------

    # Connect button callbacks
    button_name_to_onclick_fn = {
        "update_options": update_values,
        "save": save_button,
        "show_config_button": fetchValues,
        "save_to_all_sessions": save_to_all_sessions_button,
    }
    store_labeling_selector.attach_callbacks(button_name_to_onclick_fn)
    store_labeling_selector.attach_overwrite_mode_watcher(overwrite_button_actions)
    store_labeling_selector.attach_run_name_watcher(run_name_input_changed)
    # The page opens in create-new-run mode, so fill the run name with the next free integer;
    # the run-name watcher resolves it to the run folder Save will create.
    store_labeling_selector.set_run_name(
        parse_run_name(
            show_dir(folder_path, output_root_folder=output_root_folder, input_root_folder=input_root_folder)
        )
    )

    if npm_interactive is not None:
        store_labeling_instructions.confirm_button.on_click(confirm_npm_configuration)
    if store_ids_by_other_session:
        store_labeling_selector.show_save_to_all_sessions_button()

    # The selector sits beside the instructions when the page has room for both and wraps below them when not,
    # growing to fill whatever width is left on its line.
    store_labeling_selector.widget.styles = {"flex": "1 1 600px"}
    template.main.append(
        pn.FlexBox(store_labeling_instructions.widget, store_labeling_selector.widget, sizing_mode="stretch_width")
    )

    # Expose hooks/widgets so tests can drive the page headlessly without a browser.
    template._hooks = {
        "save_button": save_button,
        "save_to_all_sessions_button": save_to_all_sessions_button,
        "confirm_npm_configuration": confirm_npm_configuration,
    }
    template._widgets = {"instructions": store_labeling_instructions, "selector": store_labeling_selector}

    return template


def _compute_npm_channel_previews(
    inputParameters: dict[str, object], folder_path: str
) -> dict[str, dict[str, np.ndarray]]:
    """Decompose the NPM session in memory and return chev/chod/chpr preview traces.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; supplies ``noChannels`` and the NPM
        configuration populated by :func:`read_header`.
    folder_path : str
        Absolute path to the NPM session directory.

    Returns
    -------
    dict
        Maps each chev/chod/chpr channel name to ``{"x": timestamps, "y": data}``.
    """
    extractor = NpmRecordingExtractor(
        folder_path=folder_path,
        num_ch=inputParameters.get("noChannels", DEFAULT_NUM_CHANNELS),
        npm_timestamp_column_name=inputParameters.get("npm_timestamp_column_name"),
        npm_time_unit=inputParameters.get("npm_time_unit"),
        npm_split_events=inputParameters.get("npm_split_events"),
    )
    streams = extractor.decompose()
    previews = {}
    for name, stream in streams.items():
        if "data" in stream and ("chev" in name or "chod" in name or "chpr" in name):
            x = stream["timestamps"]
            y = stream["data"]
            # chod/chpr borrow chev's timestamps, which can be one sample shorter
            # than their own data (ragged interleaving); align lengths for plotting.
            n = min(len(x), len(y))
            previews[name] = {"x": x[:n], "y": y[:n]}
    return previews


def read_header(
    inputParameters: dict[str, object], num_ch: int, folder_path: str
) -> tuple[list[str], list[str], dict[str, object] | None]:
    """Discover events and feature flags for a single session folder.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; checked for DANDI mode and NPM
        configuration.
    num_ch : int
        Number of photometry channels (used by NPM extractor discovery).
    folder_path : str
        Absolute path to the session directory.

    Returns
    -------
    events : list of str
        Unique event names discovered across all acquisition formats present.
        NPM events are excluded when ``npm_interactive`` is returned, since they
        depend on choices the user has not yet made.
    flags : list of str
        Feature flags (e.g. ``"data_np_v2"``) from the discovered formats.
    npm_interactive : dict or None
        When NPM data is present, the probe outputs (``multiple_event_ttls``,
        ``timestamp_column_options``) needed to build the on-page NPM
        configuration form. NPM discovery is deferred to the form's confirm
        callback because event names depend on the answers. ``None`` otherwise.
    """
    # DANDI mode bypasses local format detection — discover events via streaming
    if inputParameters.get("mode") == "dandi":
        dandi_uri = inputParameters["dandi_uri_map"][folder_path]
        events, flags = DandiNwbRecordingExtractor.discover_events_and_flags(folder_path=dandi_uri)
        return events, flags, None

    all_formats = detect_acquisition_formats(folder_path)

    # NPM: probe the files for the configuration form and defer NPM
    # discovery/decomposition until the user confirms their choices (the derived
    # event names change with the split-events answer).
    npm_interactive = None
    if "npm" in all_formats:
        npm_interactive = {
            "multiple_event_ttls": NpmRecordingExtractor.has_multiple_event_ttls(folder_path=folder_path),
            "timestamp_column_options": NpmRecordingExtractor.timestamp_column_options(folder_path=folder_path),
        }

    events, flags = [], []
    existing_events = set()

    for format in sorted(all_formats):
        # NPM discovery is deferred to the configuration form's confirm callback.
        if format == "npm":
            continue
        if format == "nwb":
            fmt_events, fmt_flags = NwbRecordingExtractor.discover_events_and_flags(folder_path=folder_path)
        elif format == "tdt":
            fmt_events, fmt_flags = TdtRecordingExtractor.discover_events_and_flags(folder_path=folder_path)
        elif format == "doric":
            fmt_events, fmt_flags = DoricRecordingExtractor.discover_events_and_flags(folder_path=folder_path)
        elif format == "csv":
            fmt_events, fmt_flags = CsvRecordingExtractor.discover_events_and_flags(folder_path=folder_path)
        elif format == "pyphotometry":
            fmt_events, fmt_flags = PyPhotometryRecordingExtractor.discover_events_and_flags(folder_path=folder_path)
        else:
            raise ValueError(
                f"Format not recognized: '{format}'. Expected one of 'nwb', 'tdt', 'csv', 'doric', 'npm', "
                "'pyphotometry'."
            )

        for event in fmt_events:
            if event not in existing_events:
                events.append(event)
                existing_events.add(event)

        for flag in fmt_flags:
            flags.append(flag)

    return events, flags, npm_interactive


def orchestrate_store_labeling_page(
    inputParameters: dict[str, object], *, on_saved: Callable[[], None] | None = None
) -> None:
    """Build the Label Stores page for every selected session folder and offer each one.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``session_folders``,
        ``isosbestic_control``, and ``noChannels``.
    on_saved : callable, optional
        Called with no arguments after each successful Save on any of the pages.
    """
    session_folders = inputParameters["session_folders"]
    isosbestic_control = inputParameters["isosbestic_control"]
    num_ch = inputParameters.get("noChannels", DEFAULT_NUM_CHANNELS)

    logger.info(session_folders)

    headers = {folder_path: read_header(inputParameters, num_ch, folder_path) for folder_path in session_folders}
    # An NPM session's store ids are known only once its NPM configuration is confirmed.
    store_ids_by_session = {
        folder_path: (events if npm_interactive is None else None)
        for folder_path, (events, _, npm_interactive) in headers.items()
    }
    for folder_path, (events, flags, npm_interactive) in headers.items():
        store_ids_by_other_session = {
            other_folder_path: store_ids
            for other_folder_path, store_ids in store_ids_by_session.items()
            if other_folder_path != folder_path
        }
        template = build_store_labeling_template(
            events,
            flags,
            folder_path,
            isosbestic_control=bool(isosbestic_control),
            inputParameters=inputParameters,
            npm_interactive=npm_interactive,
            on_saved=on_saved,
            store_ids_by_other_session=store_ids_by_other_session,
        )
        page_links.offer_template(name=Path(folder_path).name, template=template)
    logger.info("#" * 400)
