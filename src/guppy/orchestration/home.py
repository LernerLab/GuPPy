import logging
from collections.abc import Callable
from contextvars import copy_context
from importlib.metadata import version
from pathlib import Path
from threading import Thread

import panel as pn

from .artifact_view import open_artifact_view
from .assigned_parameters import ASSIGN_MODE
from .export_nwb import run_export_nwb_step
from .group_analysis import run_group_analysis_step
from .group_labeling import orchestrate_group_labeling_page
from .import_custom_events import orchestrate_custom_events_page
from .metadata import orchestrate_metadata_page
from .preprocess import run_preprocess_step, run_remove_artifacts_step
from .preprocess_view import open_preprocess_view
from .psth import run_psth_step
from .raw_data_view import open_raw_data_view
from .read_raw_data import run_read_raw_data_step
from .run_through import run_steps_2_to_4
from .select_artifact_windows import orchestrate_select_artifact_windows
from .session_table import orchestrate_session_table_page
from .store_labeling import orchestrate_store_labeling_page
from .tonic_analysis import orchestrate_tonic_analysis
from .transients_view import open_transients_view
from .visualize import visualizeResults
from ..frontend.header import guppy_header_template
from ..frontend.input_parameters import ParameterForm
from ..frontend.page_area import PageArea
from ..frontend.session_status import SessionStatusTable
from ..frontend.sidebar import GROUP_STEPS, RECORDED_STEPS, Sidebar
from ..utils import page_links
from ..utils.progress import StepProgress, _current_step
from ..visualization.palette import apply_plot_defaults

logger = logging.getLogger(__name__)


def build_homepage(
    *,
    input_root_folder: str | None = None,
    output_root_folder: str | None = None,
    use_bundled_dandi_cache: bool = True,
) -> pn.template.BootstrapTemplate:
    """
    Build and return the GuPPy Panel web-application template.

    Parameters
    ----------
    input_root_folder : str or None, optional
        Directory the session folders live under, pre-selected in the form.
    output_root_folder : str or None, optional
        Directory the mirrored output tree is written into, pre-selected in the form.
    use_bundled_dandi_cache : bool, optional
        Whether the DANDI catalog filter falls back on the dandiset verdicts shipped with GuPPy.

    Returns
    -------
    template : pn.template.BootstrapTemplate
        Fully wired Panel template ready to be served or shown.
    """
    # Naming the extensions here keeps their JavaScript in every session's page, not only the first
    # one served, since a session's pn.extension call replaces the extensions declared before it.
    # Every page a step opens is shown inside this one, so it names what those pages use too.
    pn.extension("tabulator", "codeeditor", notifications=True)
    current_dir = str(Path.cwd())
    # Guards against launching a second pipeline step while one is still running — the
    # handlers no longer block the IOLoop, so without this a user could start overlapping
    # runs that clobber the shared progress file and output directories.
    step_running = {"active": False}

    apply_plot_defaults()
    template = guppy_header_template(
        page_name="Guided Photometry Analysis in Python", title="GuPPy: Guided Photometry Analysis in Python"
    )
    # Right-aligned in the header bar so the running version is visible without scrolling
    # the long sidebar, and is not mistaken for another pipeline step.
    template.header.append(
        pn.pane.Markdown(
            f"GuPPy {version('guppy-neuro')}",
            styles={"margin-left": "auto", "margin-right": "1em"},
            css_classes=["small"],
        )
    )
    parameter_form = ParameterForm(
        template=template,
        input_root_folder=input_root_folder,
        output_root_folder=output_root_folder,
        use_bundled_dandi_cache=use_bundled_dandi_cache,
    )
    sidebar = Sidebar(template=template)
    session_status = SessionStatusTable(
        step_titles={
            step: getattr(sidebar, button_name).name
            for button_name, step in RECORDED_STEPS.items()
            if step not in GROUP_STEPS
        },
        styles=parameter_form.styles,
    )
    page_area = PageArea(home=pn.Column(*template.main.objects, session_status.card, sizing_mode="stretch_width"))
    template.main[:] = [page_area.tabs]

    # ------------------------------------------------------------------------------------------------------------------
    # onclick closure functions for sidebar buttons
    def _getInputParametersOrNotify(*, require_selected_outputs: bool = False) -> dict[str, object] | None:
        try:
            input_parameters = parameter_form.getInputParameters()
            if require_selected_outputs:
                parameter_form.validate_selected_runs_for_consumers()
            return input_parameters
        except Exception as e:
            pn.state.notifications.error(str(e), duration=0)
            return None

    def _collect_page(
        produce_pages: Callable[[], None],
        *,
        title: str | None = None,
        plural_noun: str | None = None,
    ) -> page_links.Page | None:
        # The one page produce_pages offers, or None when it offered none. Pages offered one per
        # session or run are combined into one page, an in-page tab each, named by title and
        # plural_noun.
        with page_links.collect() as pages:
            produce_pages()
        if not pages:
            return None
        if len(pages) == 1:
            (page,) = pages
            name = page.name if title is None else f"{title} — {page.name}"
            return page_links.Page(name=name, content=page.content)
        # Only the visible tab renders, so a dozen dashboards do not all draw at once.
        tabs = pn.Tabs(*[(page.name, page.content) for page in pages], dynamic=True, sizing_mode="stretch_width")
        return page_links.Page(name=f"{title} — {len(pages)} {plural_noun}", content=tabs)

    def _show(key: str, page: page_links.Page | None) -> None:
        if page is not None:
            page_area.show(key=key, name=page.name, content=page.content)

    def _open_saved_results(button_name: str) -> Callable[[], None]:
        # Opens the results already on disk for whatever is selected when the button is clicked.
        def open_results() -> None:
            inputParameters = _getInputParametersOrNotify(require_selected_outputs=True)
            if inputParameters is None:
                return
            open_view = {
                "read_rawData": open_raw_data_view,
                "preprocess": open_preprocess_view,
                "remove_artifacts": open_artifact_view,
                "psth_computation": open_transients_view,
            }[button_name]
            _show(button_name, _collect_page(lambda: open_view(inputParameters["session_folders"], inputParameters)))

        return open_results

    def _show_session_status(event: object = None) -> None:
        session_status.show(
            run_folders_by_session=parameter_form.run_folders_by_session(),
            selected_run_folders=list(parameter_form.outputs_selector.value or []),
            input_root_folder=parameter_form.input_root_folder,
        )

    def _show_completed_steps(event: object = None) -> None:
        # Read back what the selected folders record, so a reopened homepage shows how far the
        # pipeline got, and offer the results of every step finished in all of them.
        summaries = sidebar.show_completed_steps(
            run_folders=list(parameter_form.outputs_selector.value or []),
            group_folders=list(parameter_form.group_folders_selector.value or []),
        )
        _show_session_status()
        for button_name in sidebar.results_buttons:
            if sidebar.statuses[button_name].running:
                continue
            summary = summaries[button_name]
            finished_everywhere = 0 < summary.completed_count == summary.folder_count
            sidebar.show_results(
                button_name=button_name,
                open_results=_open_saved_results(button_name) if finished_everywhere else None,
            )

    def _on_folder_saved(button_name: str) -> Callable[[], None]:
        # Label Stores and Label Groups create a folder the selection may not include yet, so the
        # step is marked done for this session whatever the selected folders record.
        def on_saved() -> None:
            _show_completed_steps()
            sidebar.statuses[button_name].set_done()

        return on_saved

    def _opens_page(button_name: str, open_page: Callable[[], page_links.Page | None]) -> Callable[[object], None]:
        # A click handler that shows the page open_page returns, if any, on the homepage. A step
        # that records its completion shows that record instead of when its page was opened.
        def onclick(event: object = None) -> None:
            page = open_page()
            _show(button_name, page)
            if page is not None and button_name not in RECORDED_STEPS:
                sidebar.statuses[button_name].set_opened()

        return onclick

    def _run_worker_with_progress(
        worker: Callable[[dict[str, object]], None],
        button_name: str,
        *,
        add_curr_dir: bool = False,
        require_selected_outputs: bool = True,
        on_success: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        # Shared launch pattern for the pipeline steps that run a worker in a background
        # thread while the step's progress bar reports what the worker has emitted.
        if step_running["active"]:
            pn.state.notifications.error("A pipeline step is already running; wait for it to finish.", duration=0)
            return
        inputParameters = _getInputParametersOrNotify(require_selected_outputs=require_selected_outputs)
        if inputParameters is None:
            return
        if add_curr_dir:
            inputParameters["curr_dir"] = current_dir

        status = sidebar.statuses[button_name]
        status.set_running()
        if button_name in sidebar.results_buttons:
            # The previous run's results are being overwritten.
            sidebar.show_results(button_name=button_name, open_results=None)

        # Bind the step's progress sink for the worker only. Running the setter inside the
        # copied context confines the binding to the thread that context carries, leaving
        # this handler's own context untouched.
        step = StepProgress()
        context = copy_context()
        context.run(_current_step.set, step)

        step_running["active"] = True
        thread = Thread(target=context.run, args=(worker, inputParameters))
        thread.start()

        # Poll progress from a periodic callback on the server IOLoop rather than
        # busy-looping and joining the worker here. A synchronous wait would block the
        # IOLoop for the whole step, so the main app would stop answering websocket
        # heartbeats and the browser tab would drop its connection and never recover.
        poller: dict[str, object] = {}

        shown_stage = {"stage": None}

        def poll() -> None:
            status.progress.max = max(step.total, 1)
            status.progress.value = min(step.value, status.progress.max)
            if step.stage is not None and step.stage != shown_stage["stage"]:
                shown_stage["stage"] = step.stage
                status.show_stage(stage=step.stage)
            # Completion is the worker thread finishing, never the counter reaching its
            # total: a step whose declared total undercounts its real work would otherwise
            # report success partway through and open its result view against half-written
            # output.
            if not thread.is_alive():
                poller["callback"].stop()
                step_running["active"] = False
                for warning in step.warnings:
                    pn.state.notifications.warning(warning, duration=0)
                # Refreshed on failure too: a step that failed for some sessions still finished the
                # rest, and steps downstream of this one may now be out of date.
                _show_completed_steps()
                if step.error_message:
                    status.set_failed()
                    # A multi-step run names the part that failed.
                    error_message = step.error_message if step.stage is None else f"{step.stage}: {step.error_message}"
                    pn.state.notifications.error(error_message, duration=0)
                else:
                    status.set_done()
                    if on_success is not None:
                        # e.g. offer the step's result view once compute succeeded.
                        on_success(inputParameters)

        poller["callback"] = pn.state.add_periodic_callback(poll, period=100)

    def _open_session_table() -> page_links.Page | None:
        inputParameters = _getInputParametersOrNotify()
        if inputParameters is None:
            return None
        try:
            return _collect_page(
                lambda: orchestrate_session_table_page(
                    input_root_folder=inputParameters["input_root_folder"],
                    output_root_folder=inputParameters["output_root_folder"],
                    session_folders=list(inputParameters["session_folders"]),
                    on_saved=sidebar.statuses["session_table"].set_done,
                )
            )
        except ValueError as e:
            pn.state.notifications.error(str(e), duration=0)
            return None

    def _open_custom_events() -> page_links.Page | None:
        inputParameters = _getInputParametersOrNotify()
        if inputParameters is None:
            return None
        return _collect_page(
            lambda: orchestrate_custom_events_page(inputParameters),
            title="Import Custom Events",
            plural_noun="sessions",
        )

    def _open_label_stores() -> page_links.Page | None:
        inputParameters = _getInputParametersOrNotify()
        if inputParameters is None:
            return None
        mark_saved = _on_folder_saved("open_label_stores")

        def on_saved() -> None:
            # Each Save on a Label Stores page creates a run folder; re-list the runs so it appears here.
            parameter_form.refresh_individual_outputs()
            mark_saved()

        # Each in-page tab labels a group of sessions, so the step's tab carries no session count or name.
        page = _collect_page(
            lambda: orchestrate_store_labeling_page(inputParameters, on_saved=on_saved),
            title="Label Stores",
            plural_noun="pages",
        )
        if page is None:
            return None
        return page_links.Page(name="Label Stores", content=page.content)

    def _open_visualization() -> page_links.Page | None:
        # Unlike steps 2-4, visualization can run on groups alone, so it does not require
        # every selected session to have a run picked. visualizeResults reports what is
        # actually missing.
        inputParameters = _getInputParametersOrNotify()
        if inputParameters is None:
            return None
        try:
            return _collect_page(lambda: visualizeResults(inputParameters), title="Visualization")
        except ValueError as e:
            pn.state.notifications.error(str(e), duration=0)
            return None

    def _open_select_artifact_windows() -> page_links.Page | None:
        inputParameters = _getInputParametersOrNotify(require_selected_outputs=True)
        if inputParameters is None:
            return None
        try:
            return _collect_page(
                lambda: orchestrate_select_artifact_windows(inputParameters, on_saved=_show_completed_steps)
            )
        except ValueError as e:
            pn.state.notifications.error(str(e), duration=0)
            return None

    def _open_tonic_analysis() -> page_links.Page | None:
        inputParameters = _getInputParametersOrNotify(require_selected_outputs=True)
        if inputParameters is None:
            return None
        try:
            return _collect_page(lambda: orchestrate_tonic_analysis(inputParameters, on_saved=_show_completed_steps))
        except ValueError as e:
            pn.state.notifications.error(str(e), duration=0)
            return None

    def _open_label_groups() -> page_links.Page | None:
        inputParameters = _getInputParametersOrNotify()
        if inputParameters is None:
            return None
        mark_saved = _on_folder_saved("label_groups")

        def on_saved() -> None:
            parameter_form.refresh_group_folders()
            mark_saved()

        page = None
        try:
            page = _collect_page(lambda: orchestrate_group_labeling_page(inputParameters, on_saved=on_saved))
        except ValueError as e:
            pn.state.notifications.error(str(e), duration=0)
        # A group defined just now becomes selectable without re-navigating the browser.
        parameter_form.refresh_group_folders()
        return page

    def _open_metadata() -> page_links.Page | None:
        inputParameters = _getInputParametersOrNotify(require_selected_outputs=True)
        if inputParameters is None:
            return None
        try:
            return _collect_page(
                lambda: orchestrate_metadata_page(inputParameters, on_saved=_show_completed_steps),
                title="Input Metadata",
                plural_noun="sessions",
            )
        except ValueError as e:
            pn.state.notifications.error(str(e), duration=0)
            return None

    onclickSessionTable = _opens_page("session_table", _open_session_table)
    onclickImportCustomEvents = _opens_page("import_custom_events", _open_custom_events)
    onclickLabelStores = _opens_page("open_label_stores", _open_label_stores)
    onclickVisualization = _opens_page("open_visualization", _open_visualization)
    onclickSelectArtifactWindows = _opens_page("select_artifact_windows", _open_select_artifact_windows)
    onclickTonicAnalysis = _opens_page("tonic_analysis", _open_tonic_analysis)
    onclickLabelGroups = _opens_page("label_groups", _open_label_groups)
    onclickMetadata = _opens_page("open_metadata", _open_metadata)

    def _open_results(
        *, button_name: str, open_view: Callable[[list, dict[str, object]], None]
    ) -> Callable[[dict[str, object]], None]:
        # A step's on_success that opens its results tab as soon as it finishes, and points its
        # Show results button at the same tab so a closed one can be brought back.
        def on_success(inputParameters: dict[str, object]) -> None:
            def open_results() -> None:
                _show(
                    button_name,
                    _collect_page(lambda: open_view(inputParameters["session_folders"], inputParameters)),
                )

            sidebar.show_results(button_name=button_name, open_results=open_results)
            open_results()

        return on_success

    def onclickreaddata(event: object = None) -> None:
        _run_worker_with_progress(
            run_read_raw_data_step,
            "read_rawData",
            on_success=_open_results(button_name="read_rawData", open_view=open_raw_data_view),
        )

    def onclickpreprocess(event: object = None) -> None:
        _run_worker_with_progress(
            run_preprocess_step,
            "preprocess",
            on_success=_open_results(button_name="preprocess", open_view=open_preprocess_view),
        )

    def onclickRemoveArtifacts(event: object = None) -> None:
        _run_worker_with_progress(
            run_remove_artifacts_step,
            "remove_artifacts",
            on_success=_open_results(button_name="remove_artifacts", open_view=open_artifact_view),
        )

    def onclickpsth(event: object = None) -> None:
        _run_worker_with_progress(
            run_psth_step,
            "psth_computation",
            add_curr_dir=True,
            on_success=_open_results(button_name="psth_computation", open_view=open_transients_view),
        )

    def onclickGroupAnalysis(event: object = None) -> None:
        def _list_new_group(inputParameters: dict[str, object]) -> None:
            # Make the group just written selectable for visualization without
            # requiring the user to re-pick the destination directory.
            parameter_form.refresh_group_folders()
            pn.state.notifications.success("Group Analysis complete.")

        # The group step reads the group selectors, not files_1's selected runs.
        _run_worker_with_progress(
            run_group_analysis_step,
            "group_analysis",
            require_selected_outputs=False,
            on_success=_list_new_group,
        )

    def onclickRunSteps2To4(event: object = None) -> None:
        def _notify_finished(inputParameters: dict[str, object]) -> None:
            # Each step's status and View Results button already show the outcome; group folders
            # the run wrote become selectable for visualization.
            parameter_form.refresh_group_folders()
            pn.state.notifications.success("Steps 2–4 complete for every selected run.")

        _run_worker_with_progress(run_steps_2_to_4, "run_steps_2_to_4", add_curr_dir=True, on_success=_notify_finished)

    def onclickExportNwb(event: object = None) -> None:
        def _notify_exported(inputParameters: dict[str, object]) -> None:
            # The export writes its .nwb files into the output directories and opens no result
            # view, so this notification is the only sign the step finished. A partial failure
            # takes the error branch instead, so this only fires when every session succeeded.
            pn.state.notifications.success("Export to NWB complete.")

        _run_worker_with_progress(run_export_nwb_step, "export_nwb", on_success=_notify_exported)

    # ------------------------------------------------------------------------------------------------------------------

    button_name_to_onclick_fn = {
        "session_table": onclickSessionTable,
        "import_custom_events": onclickImportCustomEvents,
        "open_label_stores": onclickLabelStores,
        "read_rawData": onclickreaddata,
        "preprocess": onclickpreprocess,
        "select_artifact_windows": onclickSelectArtifactWindows,
        "remove_artifacts": onclickRemoveArtifacts,
        "tonic_analysis": onclickTonicAnalysis,
        "psth_computation": onclickpsth,
        "label_groups": onclickLabelGroups,
        "group_analysis": onclickGroupAnalysis,
        "run_steps_2_to_4": onclickRunSteps2To4,
        "open_visualization": onclickVisualization,
        "open_metadata": onclickMetadata,
        "export_nwb": onclickExportNwb,
    }
    sidebar.attach_callbacks(button_name_to_onclick_fn=button_name_to_onclick_fn)
    sidebar.add_to_template()

    def _turn_steps_off_while_assigning(event: object) -> None:
        # Assigning is setting parameters aside for later, so nothing runs until the card
        # leaves Assign to Runs.
        for button_name in button_name_to_onclick_fn:
            getattr(sidebar, button_name).disabled = event.new == ASSIGN_MODE

    parameter_form.parameter_mode.param.watch(_turn_steps_off_while_assigning, "value")
    parameter_form.outputs_selector.param.watch(_show_completed_steps, "value")
    # The status table lists every run of the selected sessions, so a change of sessions or roots
    # re-reads it even when the run selection itself stays the same.
    parameter_form.files_1.param.watch(_show_session_status, "value")
    parameter_form.dandi_file_panel.attach_asset_selection_watcher(callback=_show_session_status)
    parameter_form.source_mode.param.watch(_show_session_status, "value")
    parameter_form.input_root_selector.param.watch(_show_session_status, "value")
    parameter_form.output_root_selector.param.watch(_show_session_status, "value")
    parameter_form.same_root_checkbox.param.watch(_show_session_status, "value")
    parameter_form.group_folders_selector.param.watch(_show_completed_steps, "value")
    _show_completed_steps()

    # Expose minimal hooks and widgets to enable programmatic testing
    template._hooks = {
        "onclickVisualization": onclickVisualization,
        "onclickMetadata": onclickMetadata,
        "onclickExportNwb": onclickExportNwb,
        "onclickSessionTable": onclickSessionTable,
        "onclickImportCustomEvents": onclickImportCustomEvents,
        "onclickLabelStores": onclickLabelStores,
        "onclickreaddata": onclickreaddata,
        "onclickpreprocess": onclickpreprocess,
        "onclickSelectArtifactWindows": onclickSelectArtifactWindows,
        "onclickRemoveArtifacts": onclickRemoveArtifacts,
        "onclickTonicAnalysis": onclickTonicAnalysis,
        "onclickpsth": onclickpsth,
        "onclickLabelGroups": onclickLabelGroups,
        "onclickGroupAnalysis": onclickGroupAnalysis,
        "onclickRunSteps2To4": onclickRunSteps2To4,
        "getInputParameters": parameter_form.getInputParameters,
    }
    template._widgets = {
        "files_1": parameter_form.files_1,
        "outputs_selector": parameter_form.outputs_selector,
        "parameter_mode": parameter_form.parameter_mode,
        "source_mode": parameter_form.source_mode,
        "dandi_file_panel": parameter_form.dandi_file_panel,
        "group_folders_selector": parameter_form.group_folders_selector,
        "same_root_checkbox": parameter_form.same_root_checkbox,
        "output_root_selector": parameter_form.output_root_selector,
        "input_root_selector": parameter_form.input_root_selector,
        "statuses": sidebar.statuses,
        "results_buttons": sidebar.results_buttons,
        "page_area": page_area,
        "session_status": session_status,
        "sidebar": sidebar,
    }

    return template
