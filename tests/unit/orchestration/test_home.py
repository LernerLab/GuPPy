import re
import threading
import time
from importlib.metadata import version
from pathlib import Path

import panel as pn
import pytest

import guppy
from guppy.orchestration.home import build_homepage
from guppy.utils import page_links, progress
from guppy.utils.completed_steps import record_step_completion
from guppy.utils.utils import run_folder_for_run


def poll_until_stopped(capture_periodic, timeout=3.0):
    """Drive the poll callback the way the IOLoop would, until it reports the step finished.

    Completion is the worker thread exiting, which happens shortly after the worker body
    returns, so a single poll can land while the thread is still winding down.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        capture_periodic["poll"]()
        if capture_periodic["callback"].stopped:
            return
        time.sleep(0.01)
    raise AssertionError("poll callback never reported the step finished")


@pytest.fixture
def homepage(panel_extension, tmp_path):
    """Build a fresh homepage template for each test, pointed at ``tmp_path``.

    Sessions selected by the tests below live under ``tmp_path``, so it serves as the
    data root; the output tree is mirrored into a sibling directory.
    """
    template = build_homepage()
    output_root_folder = tmp_path / "guppy_output"
    output_root_folder.mkdir(parents=True, exist_ok=True)
    template._widgets["input_root_selector"].value = [str(tmp_path)]
    template._widgets["output_root_selector"].value = [str(output_root_folder)]
    return template


def test_returns_bootstrap_template(homepage):
    assert isinstance(homepage, pn.template.BootstrapTemplate)


def test_title_names_guppy(homepage):
    assert homepage.title == "GuPPy: Guided Photometry Analysis in Python"


def test_header_shows_installed_version(homepage):
    # The wordmark leads the header; the version follows it.
    version_pane = homepage.header.objects[1]
    assert version_pane.object == f"GuPPy {version('guppy-neuro')}"


class TestBranding:
    def test_header_shows_guppy_mark(self, homepage):
        assert Path(homepage.logo) == Path(guppy.__file__).parent / "assets" / "GuppyMark.png"
        assert Path(homepage.logo).is_file()

    def test_browser_tab_shows_guppy_favicon(self, homepage):
        assert Path(homepage.favicon) == Path(guppy.__file__).parent / "assets" / "favicon.png"
        assert Path(homepage.favicon).is_file()

    def test_header_is_white(self, homepage):
        assert (homepage.header_background, homepage.header_color) == ("#FFFFFF", "#212529")

    def test_header_names_the_app_beside_the_wordmark(self, homepage):
        wordmark = homepage.header.objects[0].object

        assert 'alt="GuPPy"' in wordmark
        assert ">Guided Photometry Analysis in Python</span>" in wordmark


def test_hooks_omits_removed_save_parameters_hook(homepage):
    # The manual "Save Input Parameters" button (and its onclickProcess hook) was
    # removed; each consuming step now writes the snapshot automatically.
    assert "onclickProcess" not in homepage._hooks


def test_hooks_contains_onclick_visualization(homepage):
    assert "onclickVisualization" in homepage._hooks
    assert callable(homepage._hooks["onclickVisualization"])


def test_hooks_contains_get_input_parameters(homepage):
    assert "getInputParameters" in homepage._hooks
    assert callable(homepage._hooks["getInputParameters"])


def test_widgets_contains_files_1(homepage):
    assert "files_1" in homepage._widgets
    assert hasattr(homepage._widgets["files_1"], "value")


def test_get_input_parameters_returns_dict(homepage, tmp_path):
    folder = tmp_path / "session1"
    folder.mkdir()
    homepage._widgets["files_1"].value = [str(folder)]

    result = homepage._hooks["getInputParameters"]()
    assert isinstance(result, dict)


def test_onclick_surfaces_no_folder_selected_as_panel_notification(homepage, monkeypatch):
    """When no folder is selected, getInputParameters raises and the click
    handler must surface the error as a persistent Panel notification (duration=0)
    rather than letting it propagate, and must not invoke the underlying worker."""
    homepage._widgets["files_1"].value = []

    visualize_calls = []
    monkeypatch.setattr(
        "guppy.orchestration.home.visualizeResults",
        lambda params: visualize_calls.append(params),
    )

    captured_notifications = []

    def fake_error(message, *, duration):
        captured_notifications.append({"message": message, "duration": duration})

    monkeypatch.setattr(pn.state.notifications, "error", fake_error)

    # Must not raise — the exception is caught and forwarded to Panel
    homepage._hooks["onclickVisualization"]()

    assert len(captured_notifications) == 1
    assert "No folder is selected for analysis" in captured_notifications[0]["message"]
    assert captured_notifications[0]["duration"] == 0
    assert visualize_calls == []


def test_onclick_visualization_surfaces_value_error_as_panel_notification(homepage, tmp_path, monkeypatch):
    """When visualizeResults raises ValueError the error must be surfaced as a
    persistent Panel error notification (duration=0) rather than propagated to
    the caller."""
    folder = tmp_path / "session1"
    folder.mkdir()
    homepage._widgets["files_1"].value = [str(folder)]

    error_text = "Metric 'z_score' not found in step-4 outputs"

    def _raise(params):
        raise ValueError(error_text)

    monkeypatch.setattr(
        "guppy.orchestration.home.visualizeResults",
        _raise,
    )

    captured_notifications = []

    def fake_error(message, *, duration):
        captured_notifications.append({"message": message, "duration": duration})

    monkeypatch.setattr(pn.state.notifications, "error", fake_error)

    # Must not raise — the ValueError is caught and forwarded to Panel
    homepage._hooks["onclickVisualization"]()

    assert len(captured_notifications) == 1
    assert error_text in captured_notifications[0]["message"]
    assert captured_notifications[0]["duration"] == 0


class TestMetadataHook:
    """Step 6 opens a page synchronously; Step 7's export goes through STEP_HANDLERS below."""

    def test_hooks_contain_metadata_and_export(self, homepage):
        assert callable(homepage._hooks["onclickMetadata"])
        assert callable(homepage._hooks["onclickExportNwb"])

    def test_onclick_metadata_invokes_worker_with_input_parameters(self, homepage, selected_session, monkeypatch):
        worker_calls = []
        monkeypatch.setattr(
            "guppy.orchestration.home.orchestrate_metadata_page",
            lambda params, on_saved: worker_calls.append(params),
        )

        homepage._hooks["onclickMetadata"]()

        assert len(worker_calls) == 1
        assert isinstance(worker_calls[0], dict)

    def test_onclick_metadata_no_folder_notifies_and_skips_worker(self, homepage, monkeypatch):
        homepage._widgets["files_1"].value = []

        worker_calls = []
        monkeypatch.setattr(
            "guppy.orchestration.home.orchestrate_metadata_page",
            lambda params, on_saved: worker_calls.append(params),
        )

        captured = []
        monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: captured.append(message))

        homepage._hooks["onclickMetadata"]()

        assert worker_calls == []
        assert any("No folder is selected for analysis" in message for message in captured)


# The pipeline steps that run a worker in a background thread behind a progress bar all share
# the `_run_worker_with_progress` closure, so launch, error surfacing, and the no-folder guard
# are asserted once for all of them. Only PSTH injects `curr_dir`.
STEP_HANDLERS = [
    ("onclickreaddata", "run_read_raw_data_step", False),
    ("onclickpreprocess", "run_preprocess_step", False),
    ("onclickRemoveArtifacts", "run_remove_artifacts_step", False),
    ("onclickpsth", "run_psth_step", True),
    ("onclickExportNwb", "run_export_nwb_step", False),
    ("onclickRunSteps2To4", "run_steps_2_to_4", True),
]


@pytest.fixture
def selected_session(homepage, tmp_path):
    """Select a single session folder so getInputParameters succeeds."""
    folder = tmp_path / "session1"
    folder.mkdir()
    homepage._widgets["files_1"].value = [str(folder)]
    return folder


class _FakePeriodicCallback:
    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


@pytest.fixture
def capture_periodic(monkeypatch):
    """Capture the poll callback registered via ``pn.state.add_periodic_callback`` without running it.

    The real callback fires on the server IOLoop, which is not running in unit tests;
    capturing it lets a test drive one poll deterministically.
    """
    captured = {}

    def fake_add_periodic_callback(callback, **kwargs):
        captured["poll"] = callback
        captured["callback"] = _FakePeriodicCallback()
        return captured["callback"]

    monkeypatch.setattr(pn.state, "add_periodic_callback", fake_add_periodic_callback)
    return captured


@pytest.mark.parametrize("hook_name, worker_attr, adds_curr_dir", STEP_HANDLERS)
def test_step_handler_launches_worker_with_input_parameters(
    homepage, selected_session, monkeypatch, capture_periodic, hook_name, worker_attr, adds_curr_dir
):
    """Each step handler launches its worker in a background thread (without blocking the
    IOLoop) with the collected input parameters, and registers a progress poller. Only
    PSTH injects ``curr_dir``."""
    captured = []
    finished = threading.Event()

    def fake_worker(params):
        captured.append(params)
        finished.set()

    monkeypatch.setattr(f"guppy.orchestration.home.{worker_attr}", fake_worker)

    homepage._hooks[hook_name]()

    assert finished.wait(timeout=3), "worker thread did not run"
    assert len(captured) == 1
    assert isinstance(captured[0], dict)
    assert ("curr_dir" in captured[0]) == adds_curr_dir
    # A poller was registered on the IOLoop instead of the handler blocking on it.
    assert "poll" in capture_periodic


@pytest.mark.parametrize("hook_name, worker_attr, adds_curr_dir", STEP_HANDLERS)
def test_step_handler_surfaces_progress_error_as_panel_notification(
    homepage, selected_session, monkeypatch, capture_periodic, hook_name, worker_attr, adds_curr_dir
):
    """When the worker reports failure through the progress channel, the poll callback
    surfaces it as a persistent Panel error notification (duration=0) and stops polling."""
    finished = threading.Event()

    def worker(params):
        # The worker runs inside the context the handler bound, so the module-level
        # channel reaches the StepProgress the poller reads.
        progress.fail("Step failed")
        finished.set()

    monkeypatch.setattr(f"guppy.orchestration.home.{worker_attr}", worker)

    captured_notifications = []
    monkeypatch.setattr(
        pn.state.notifications,
        "error",
        lambda message, *, duration: captured_notifications.append({"message": message, "duration": duration}),
    )

    homepage._hooks[hook_name]()
    assert finished.wait(timeout=3), "worker thread did not run"
    poll_until_stopped(capture_periodic)

    assert captured_notifications == [{"message": "Step failed", "duration": 0}]


@pytest.mark.parametrize("hook_name, worker_attr, adds_curr_dir", STEP_HANDLERS)
def test_step_handler_no_folder_selected_skips_worker(
    homepage, monkeypatch, capture_periodic, hook_name, worker_attr, adds_curr_dir
):
    """With no folder selected, getInputParameters raises; the handler must surface the
    error and never launch the worker or register a poller."""
    homepage._widgets["files_1"].value = []

    def _should_not_run(*args, **kwargs):
        raise AssertionError("worker must not run when no folder is selected")

    monkeypatch.setattr(f"guppy.orchestration.home.{worker_attr}", _should_not_run)

    captured_notifications = []
    monkeypatch.setattr(
        pn.state.notifications,
        "error",
        lambda message, *, duration: captured_notifications.append(message),
    )

    homepage._hooks[hook_name]()

    assert len(captured_notifications) == 1
    assert "No folder is selected for analysis" in captured_notifications[0]
    # No worker launched and no poller registered.
    assert "poll" not in capture_periodic


class TestExportNwbCompletionNotification:
    """Export writes its files and opens no result view, so a completion notification is the
    only sign it finished. It was lost when the step moved onto the background-thread pattern."""

    def test_successful_export_notifies_completion(self, homepage, selected_session, monkeypatch, capture_periodic):
        finished = threading.Event()
        monkeypatch.setattr("guppy.orchestration.home.run_export_nwb_step", lambda params: finished.set())

        captured = []
        monkeypatch.setattr(pn.state.notifications, "success", lambda message: captured.append(message))

        homepage._hooks["onclickExportNwb"]()
        assert finished.wait(timeout=3), "worker thread did not run"
        poll_until_stopped(capture_periodic)

        assert captured == ["Export to NWB complete."]

    def test_failed_export_notifies_the_error_and_not_success(
        self, homepage, selected_session, monkeypatch, capture_periodic
    ):
        finished = threading.Event()

        def worker(params):
            progress.fail("NWB export failed for 1 of 1 session(s): Photo_A (run1): boom")
            finished.set()

        monkeypatch.setattr("guppy.orchestration.home.run_export_nwb_step", worker)

        successes = []
        monkeypatch.setattr(pn.state.notifications, "success", lambda message: successes.append(message))
        monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: None)

        homepage._hooks["onclickExportNwb"]()
        assert finished.wait(timeout=3), "worker thread did not run"
        poll_until_stopped(capture_periodic)

        assert successes == []


def test_poll_reports_progress_without_completing_while_worker_runs(
    homepage, selected_session, monkeypatch, capture_periodic
):
    """A worker that reports every unit of its declared total must still not be treated as
    finished while its thread is alive.

    Step 3 undercounted its own total (artifact removal was not budgeted), so a poll that
    equated "counter reached total" with "step done" fired ``on_success`` partway through
    and opened the result view against half-written output. Completion is the thread
    exiting, so reaching the total early is now only a full-looking bar.
    """
    release = threading.Event()
    reported = threading.Event()

    def worker(params):
        progress.start(2)
        progress.advance(2)
        reported.set()
        release.wait(timeout=3)

    monkeypatch.setattr("guppy.orchestration.home.run_read_raw_data_step", worker)
    notifications = []
    monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: notifications.append(message))

    homepage._hooks["onclickreaddata"]()
    assert reported.wait(timeout=3), "worker thread did not run"
    capture_periodic["poll"]()

    # The bar shows the work as complete, but the step is not.
    read_progress = homepage._widgets["statuses"]["read_rawData"].progress
    assert (read_progress.value, read_progress.max) == (2, 2)
    assert status_text(homepage, "read_rawData") == "Running…"
    assert capture_periodic["callback"].stopped is False
    assert notifications == []

    release.set()


def test_second_step_launch_is_refused_while_one_is_running(homepage, selected_session, monkeypatch, capture_periodic):
    """The handlers no longer block the IOLoop, so a run-guard must reject a second launch
    until the first finishes (the poll, which clears the guard, is not driven here)."""
    launches = []
    finished = threading.Event()

    def fake_worker(params):
        launches.append(params)
        finished.set()

    monkeypatch.setattr("guppy.orchestration.home.run_read_raw_data_step", fake_worker)
    notifications = []
    monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: notifications.append(message))

    homepage._hooks["onclickreaddata"]()
    assert finished.wait(timeout=3), "first worker did not run"
    homepage._hooks["onclickreaddata"]()  # second launch while the first is still "running"

    assert len(launches) == 1
    assert any("already running" in message for message in notifications)


@pytest.fixture
def page_area(homepage):
    return homepage._widgets["page_area"]


def status_text(homepage, step_name):
    return re.sub(r"<[^>]+>", "", homepage._widgets["statuses"][step_name].message.object)


def test_main_area_holds_only_the_page_area(homepage, page_area):
    assert list(homepage.main) == [page_area.tabs]
    assert page_area.tabs._names == ["Home"]


RESULTS_HANDLERS = [
    ("onclickreaddata", "run_read_raw_data_step", "read_rawData", "open_raw_data_view", "Raw Data"),
    ("onclickpreprocess", "run_preprocess_step", "preprocess", "open_preprocess_view", "Preprocessing"),
    (
        "onclickRemoveArtifacts",
        "run_remove_artifacts_step",
        "remove_artifacts",
        "open_artifact_view",
        "Artifact Removal",
    ),
    ("onclickpsth", "run_psth_step", "psth_computation", "open_transients_view", "Transient Peaks"),
]


@pytest.mark.parametrize(
    "hook_name, worker_attr, button_name, view_attr, page_name",
    RESULTS_HANDLERS,
    ids=[button_name for _, _, button_name, _, _ in RESULTS_HANDLERS],
)
def test_step_success_opens_the_results_page_and_enables_show_results(
    homepage,
    page_area,
    selected_session,
    monkeypatch,
    capture_periodic,
    hook_name,
    worker_attr,
    button_name,
    view_attr,
    page_name,
):
    def worker(params):
        progress.start(3)
        progress.advance(3)

    results_page = pn.pane.Markdown(page_name)
    monkeypatch.setattr(f"guppy.orchestration.home.{worker_attr}", worker)
    monkeypatch.setattr(
        f"guppy.orchestration.home.{view_attr}",
        lambda session_folders, params: page_links.offer_page(name=page_name, content=results_page),
    )
    results_button = homepage._widgets["results_buttons"][button_name]
    assert results_button.visible is False

    homepage._hooks[hook_name]()
    poll_until_stopped(capture_periodic)

    assert page_area.tabs._names == ["Home", page_name]
    assert page_area.tabs.active == 1
    assert page_area.tabs[1][0] is results_page
    assert results_button.visible is True


def test_show_results_reopens_a_closed_results_tab(
    homepage, page_area, selected_session, monkeypatch, capture_periodic
):
    def worker(params):
        progress.start(1)
        progress.advance(1)

    shown = iter([pn.pane.Markdown("first"), pn.pane.Markdown("second")])
    monkeypatch.setattr("guppy.orchestration.home.run_preprocess_step", worker)
    monkeypatch.setattr(
        "guppy.orchestration.home.open_preprocess_view",
        lambda session_folders, params: page_links.offer_page(name="Preprocessing", content=next(shown)),
    )
    results_button = homepage._widgets["results_buttons"]["preprocess"]

    homepage._hooks["onclickpreprocess"]()
    poll_until_stopped(capture_periodic)
    # Closing a tab in the browser removes it from the Tabs' objects.
    page_area.tabs.pop(1)
    results_button.clicks += 1

    assert page_area.tabs._names == ["Home", "Preprocessing"]
    assert page_area.tabs.active == 1
    assert page_area.tabs[1][0].object == "second"


def test_show_results_clicked_while_open_replaces_its_tab(
    homepage, page_area, selected_session, monkeypatch, capture_periodic
):
    def worker(params):
        progress.start(1)
        progress.advance(1)

    shown = iter([pn.pane.Markdown("first"), pn.pane.Markdown("second")])
    monkeypatch.setattr("guppy.orchestration.home.run_preprocess_step", worker)
    monkeypatch.setattr(
        "guppy.orchestration.home.open_preprocess_view",
        lambda session_folders, params: page_links.offer_page(name="Preprocessing", content=next(shown)),
    )
    results_button = homepage._widgets["results_buttons"]["preprocess"]

    homepage._hooks["onclickpreprocess"]()
    poll_until_stopped(capture_periodic)
    results_button.clicks += 1

    assert page_area.tabs._names == ["Home", "Preprocessing"]
    assert page_area.tabs[1][0].object == "second"


def test_a_failed_rerun_hides_view_results(homepage, selected_session, monkeypatch, capture_periodic):
    results_button = homepage._widgets["results_buttons"]["preprocess"]
    results_button.visible = True

    def failing_worker(params):
        progress.fail("Preprocessing failed")

    monkeypatch.setattr("guppy.orchestration.home.run_preprocess_step", failing_worker)
    monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: None)

    homepage._hooks["onclickpreprocess"]()
    poll_until_stopped(capture_periodic)

    assert results_button.visible is False


def offer_label_stores_pages(*, sessions):
    """An ``orchestrate_store_labeling_page`` stand-in offering one page per session."""

    def orchestrate(params, on_saved):
        for session in sessions:
            template = pn.template.BootstrapTemplate(title=f"Label Stores - {session}")
            template.main.append(pn.pane.Markdown(f"labels for {session}"))
            page_links.offer_template(name=session, template=template)

    return orchestrate


def test_label_stores_names_a_lone_page_by_the_step(homepage, page_area, selected_session, monkeypatch):
    monkeypatch.setattr(
        "guppy.orchestration.home.orchestrate_store_labeling_page", offer_label_stores_pages(sessions=["mouse_01"])
    )

    homepage._hooks["onclickLabelStores"]()

    assert page_area.tabs._names == ["Home", "Label Stores"]
    assert page_area.tabs[1][0][0].object == "labels for mouse_01"


def test_label_stores_shows_every_session_in_one_tab(homepage, page_area, selected_session, monkeypatch):
    monkeypatch.setattr(
        "guppy.orchestration.home.orchestrate_store_labeling_page",
        offer_label_stores_pages(sessions=["mouse_01", "mouse_02"]),
    )

    homepage._hooks["onclickLabelStores"]()

    assert page_area.tabs._names == ["Home", "Label Stores"]
    assert page_area.tabs.active == 1
    session_tabs = page_area.tabs[1][0]
    assert isinstance(session_tabs, pn.Tabs)
    assert session_tabs._names == ["mouse_01", "mouse_02"]
    assert [column[0].object for column in session_tabs] == ["labels for mouse_01", "labels for mouse_02"]


def test_a_click_that_opens_nothing_adds_no_tab(homepage, page_area, monkeypatch):
    # No session is selected, so the click is refused before any page is built.
    monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: None)

    homepage._hooks["onclickLabelStores"]()

    assert page_area.tabs._names == ["Home"]
    assert page_area.tabs.active == 0


def test_a_click_that_fails_adds_no_tab(homepage, page_area, selected_session, monkeypatch):
    def fail(params, on_saved):
        raise RuntimeError("header could not be read")

    monkeypatch.setattr("guppy.orchestration.home.orchestrate_store_labeling_page", fail)

    with pytest.raises(RuntimeError):
        homepage._hooks["onclickLabelStores"]()

    assert page_area.tabs._names == ["Home"]


def test_a_step_starts_as_not_run_yet(homepage):
    assert status_text(homepage, "read_rawData") == "Not run yet"


def test_success_marks_the_step_done_and_hides_its_bar(homepage, selected_session, monkeypatch, capture_periodic):
    """A step that finishes having reported fewer units than it declared is still done."""

    def worker(params):
        progress.start(10)
        progress.advance(4)

    monkeypatch.setattr("guppy.orchestration.home.run_read_raw_data_step", worker)
    monkeypatch.setattr("guppy.orchestration.home.open_raw_data_view", lambda session_folders, params: None)

    homepage._hooks["onclickreaddata"]()
    poll_until_stopped(capture_periodic)

    assert re.fullmatch(r"✓ Done at \d\d:\d\d", status_text(homepage, "read_rawData"))
    assert homepage._widgets["statuses"]["read_rawData"].progress.visible is False


def test_failure_marks_the_step_failed_and_hides_its_bar(homepage, selected_session, monkeypatch, capture_periodic):
    def worker(params):
        progress.fail("Reading failed")

    monkeypatch.setattr("guppy.orchestration.home.run_read_raw_data_step", worker)
    monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: None)

    homepage._hooks["onclickreaddata"]()
    poll_until_stopped(capture_periodic)

    assert re.fullmatch(r"✗ Failed at \d\d:\d\d", status_text(homepage, "read_rawData"))
    assert homepage._widgets["statuses"]["read_rawData"].progress.visible is False


class TestSelectArtifactWindowsHandler:
    """The marking step runs no compute: it opens a page synchronously, with no progress bar."""

    def test_opens_the_page_with_the_collected_input_parameters(self, homepage, selected_session, monkeypatch):
        captured = []
        monkeypatch.setattr(
            "guppy.orchestration.home.orchestrate_select_artifact_windows",
            lambda params, on_saved: captured.append(params),
        )

        homepage._hooks["onclickSelectArtifactWindows"]()

        assert len(captured) == 1
        assert captured[0]["session_folders"] == [str(selected_session)]

    def test_surfaces_value_error_as_panel_notification(self, homepage, selected_session, monkeypatch):
        error_text = "No preprocessing outputs found in '/a/output_1'."

        def _raise(params, on_saved):
            raise ValueError(error_text)

        monkeypatch.setattr("guppy.orchestration.home.orchestrate_select_artifact_windows", _raise)
        captured_notifications = []
        monkeypatch.setattr(
            pn.state.notifications,
            "error",
            lambda message, *, duration: captured_notifications.append({"message": message, "duration": duration}),
        )

        # Must not raise — the ValueError is caught and forwarded to Panel.
        homepage._hooks["onclickSelectArtifactWindows"]()

        assert len(captured_notifications) == 1
        assert error_text in captured_notifications[0]["message"]
        assert captured_notifications[0]["duration"] == 0


# Steps that leave nothing on disk say when their page was opened; steps that record their
# completion keep showing that record, which opening the page does not change.
PAGE_OPENING_HANDLERS = [
    (
        "onclickImportCustomEvents",
        "orchestrate_custom_events_page",
        "Import Custom Events — Page",
        "import_custom_events",
        r"✓ Opened at \d\d:\d\d",
    ),
    (
        "onclickVisualization",
        "visualizeResults",
        "Visualization — Page",
        "open_visualization",
        r"✓ Opened at \d\d:\d\d",
    ),
    (
        "onclickSelectArtifactWindows",
        "orchestrate_select_artifact_windows",
        "Page",
        "select_artifact_windows",
        "Not run yet",
    ),
    ("onclickTonicAnalysis", "orchestrate_tonic_analysis", "Page", "tonic_analysis", "Not run yet"),
    ("onclickMetadata", "orchestrate_metadata_page", "Input Metadata — Page", "open_metadata", "Not run yet"),
]


@pytest.mark.parametrize(
    "hook_name, orchestrator, tab_name, step_name, status_pattern",
    PAGE_OPENING_HANDLERS,
    ids=[name for name, _, _, _, _ in PAGE_OPENING_HANDLERS],
)
def test_a_page_opening_click_shows_its_page_in_a_new_tab(
    homepage, page_area, selected_session, monkeypatch, hook_name, orchestrator, tab_name, step_name, status_pattern
):
    page = pn.pane.Markdown("Page")
    monkeypatch.setattr(
        f"guppy.orchestration.home.{orchestrator}",
        lambda params, on_saved=None: page_links.offer_page(name="Page", content=page),
    )

    homepage._hooks[hook_name]()

    assert page_area.tabs._names == ["Home", tab_name]
    assert page_area.tabs.active == 1
    assert page_area.tabs[1][0] is page
    assert re.fullmatch(status_pattern, status_text(homepage, step_name))


# Import Custom Events builds its pages without validating anything, so it has nothing to refuse.
REFUSING_HANDLERS = PAGE_OPENING_HANDLERS[1:]


@pytest.mark.parametrize(
    "hook_name, orchestrator, tab_name, step_name, status_pattern",
    REFUSING_HANDLERS,
    ids=[name for name, _, _, _, _ in REFUSING_HANDLERS],
)
def test_a_refused_page_opening_click_notifies_and_adds_no_tab(
    homepage, page_area, selected_session, monkeypatch, hook_name, orchestrator, tab_name, step_name, status_pattern
):
    def refuse(params, on_saved=None):
        raise ValueError("Run Step 3 first.")

    monkeypatch.setattr(f"guppy.orchestration.home.{orchestrator}", refuse)
    notifications = []
    monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: notifications.append(message))

    homepage._hooks[hook_name]()

    assert notifications == ["Run Step 3 first."]
    assert page_area.tabs._names == ["Home"]
    assert status_text(homepage, step_name) == "Not run yet"


class TestCompletedStepsOnReopen:
    """A homepage reads back the steps the selected runs record, as one would after relaunching GuPPy."""

    @pytest.fixture
    def run_folder(self, homepage, selected_session, tmp_path):
        run_folder = run_folder_for_run(
            str(selected_session),
            "1",
            output_root_folder=str(tmp_path / "guppy_output"),
            input_root_folder=str(tmp_path),
        )
        Path(run_folder).mkdir(parents=True)
        return run_folder

    def test_selecting_a_run_shows_the_steps_it_records(self, homepage, run_folder):
        record_step_completion(folders=[run_folder], step="label_stores")
        record_step_completion(folders=[run_folder], step="read_raw_data")
        record_step_completion(folders=[run_folder], step="preprocess")

        homepage._widgets["outputs_selector"].value = [run_folder]

        for step_name in ("open_label_stores", "read_rawData", "preprocess"):
            assert re.fullmatch(r"✓ Done at \d\d:\d\d", status_text(homepage, step_name))
        assert status_text(homepage, "psth_computation") == "Not run yet"
        results_buttons = homepage._widgets["results_buttons"]
        assert results_buttons["read_rawData"].visible is True
        assert results_buttons["preprocess"].visible is True
        assert results_buttons["psth_computation"].visible is False

    def test_deselecting_the_run_clears_its_steps(self, homepage, run_folder):
        record_step_completion(folders=[run_folder], step="label_stores")
        homepage._widgets["outputs_selector"].value = [run_folder]

        homepage._widgets["outputs_selector"].value = []

        assert status_text(homepage, "open_label_stores") == "Not run yet"

    def test_finishing_a_step_marks_the_steps_after_it_out_of_date(
        self, homepage, run_folder, monkeypatch, capture_periodic
    ):
        record_step_completion(folders=[run_folder], step="preprocess")
        record_step_completion(folders=[run_folder], step="psth")
        homepage._widgets["outputs_selector"].value = [run_folder]
        assert re.fullmatch(r"✓ Done at \d\d:\d\d", status_text(homepage, "psth_computation"))

        monkeypatch.setattr(
            "guppy.orchestration.home.run_preprocess_step",
            lambda params: record_step_completion(folders=[run_folder], step="preprocess"),
        )
        monkeypatch.setattr("guppy.orchestration.home.open_preprocess_view", lambda session_folders, params: None)
        homepage._hooks["onclickpreprocess"]()
        poll_until_stopped(capture_periodic)

        assert re.fullmatch(r"✓ Done at \d\d:\d\d", status_text(homepage, "preprocess"))
        assert status_text(homepage, "psth_computation") == "⚠ Out of date: Preprocess ran after it"

    def test_saving_a_page_shows_the_step_done(self, homepage, run_folder, monkeypatch):
        homepage._widgets["outputs_selector"].value = [run_folder]

        def save_on_open(params, on_saved):
            record_step_completion(folders=[run_folder], step="tonic_analysis")
            on_saved()
            page_links.offer_page(name="Page", content=pn.pane.Markdown("Page"))

        monkeypatch.setattr("guppy.orchestration.home.orchestrate_tonic_analysis", save_on_open)
        monkeypatch.setattr("guppy.orchestration.home.orchestrate_store_labeling_page", save_on_open)

        homepage._hooks["onclickTonicAnalysis"]()
        homepage._hooks["onclickLabelStores"]()

        assert re.fullmatch(r"✓ Done at \d\d:\d\d", status_text(homepage, "tonic_analysis"))
        # A new run folder Label Stores creates is not selected yet, but the save still shows.
        assert re.fullmatch(r"✓ Done at \d\d:\d\d", status_text(homepage, "open_label_stores"))


class TestLabelGroupsHandler:
    def test_opens_the_table_with_a_row_for_each_selected_session(self, homepage, page_area, tmp_path):
        sessions = [tmp_path / "mouse1" / "day1", tmp_path / "mouse2_day1"]
        for session in sessions:
            session.mkdir(parents=True)
        homepage._widgets["files_1"].value = [str(session) for session in sessions]

        homepage._hooks["onclickLabelGroups"]()

        assert page_area.tabs._names == ["Home", "Label Groups"]
        assert (tmp_path / "guppy_output" / "guppy_session_table.csv").read_text() == (
            "session\nmouse1/day1\nmouse2_day1\n"
        )

    def test_opening_the_page_marks_the_step_done_for_the_selected_runs(self, homepage, tmp_path):
        session = tmp_path / "mouse1" / "day1"
        session.mkdir(parents=True)
        run_folder = run_folder_for_run(
            str(session), "1", output_root_folder=str(tmp_path / "guppy_output"), input_root_folder=str(tmp_path)
        )
        Path(run_folder).mkdir(parents=True)
        homepage._widgets["files_1"].value = [str(session)]
        homepage._widgets["outputs_selector"].value = [run_folder]

        homepage._hooks["onclickLabelGroups"]()

        assert status_text(homepage, "label_groups").startswith("✓ Done")
        assert homepage._widgets["session_status"].table.value["Label Groups"][0].startswith("✓")

    def test_opening_the_page_offers_the_table_columns_to_group_by(self, homepage, tmp_path):
        session = tmp_path / "mouse1" / "day1"
        session.mkdir(parents=True)
        homepage._widgets["files_1"].value = [str(session)]
        (tmp_path / "guppy_output").mkdir(exist_ok=True)
        (tmp_path / "guppy_output" / "guppy_session_table.csv").write_text("session,sex\nmouse1/day1,F\n")

        homepage._hooks["onclickLabelGroups"]()

        assert homepage._widgets["group_by"].options == ["run name", "sex"]

    def test_group_by_chosen_on_the_page_reaches_the_input_parameters(self, homepage, tmp_path):
        session = tmp_path / "mouse1" / "day1"
        session.mkdir(parents=True)
        homepage._widgets["files_1"].value = [str(session)]
        (tmp_path / "guppy_output").mkdir(exist_ok=True)
        (tmp_path / "guppy_output" / "guppy_session_table.csv").write_text("session,sex\nmouse1/day1,F\n")
        homepage._hooks["onclickLabelGroups"]()

        homepage._widgets["group_by"].value = ["sex"]

        assert homepage._hooks["getInputParameters"]()["group_by"] == ["sex"]

    def test_a_column_added_on_the_page_is_offered_as_a_unit(self, homepage, page_area, tmp_path):
        session = tmp_path / "mouse1" / "day1"
        session.mkdir(parents=True)
        homepage._widgets["files_1"].value = [str(session)]
        (tmp_path / "guppy_output").mkdir(exist_ok=True)
        (tmp_path / "guppy_output" / "guppy_session_table.csv").write_text("session,subject,sex\nmouse1/day1,m1,F\n")

        homepage._hooks["onclickLabelGroups"]()

        assert homepage._widgets["unit_of_analysis"].options == ["Session", "subject", "sex"]

    def test_without_a_selected_session_notifies_and_adds_no_tab(self, homepage, page_area, monkeypatch):
        notifications = []
        monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: notifications.append(message))

        homepage._hooks["onclickLabelGroups"]()

        assert notifications == [
            "No folder is selected for analysis. Pick at least one session folder in the "
            "file selector(s) before running this step."
        ]
        assert page_area.tabs._names == ["Home"]
        assert status_text(homepage, "label_groups") == "Not run yet"


class TestSessionStatus:
    """The Session Status card lists every run of the selected sessions and what each has finished."""

    @pytest.fixture
    def run_folders(self, homepage, tmp_path):
        run_folders = []
        for session_name in ("session1", "session2"):
            (tmp_path / session_name).mkdir()
            run_folder = run_folder_for_run(
                str(tmp_path / session_name),
                "1",
                output_root_folder=str(tmp_path / "guppy_output"),
                input_root_folder=str(tmp_path),
            )
            Path(run_folder).mkdir(parents=True)
            run_folders.append(run_folder)
        return run_folders

    def test_the_card_is_the_last_on_the_homepage(self, homepage, page_area):
        home_titles = [card.title for card in page_area.home.select(pn.Card)]
        assert home_titles[-1] == "Session Status"

    def test_selecting_sessions_lists_their_runs(self, homepage, run_folders, tmp_path):
        record_step_completion(folders=[run_folders[0]], step="read_raw_data")

        homepage._widgets["files_1"].value = [str(tmp_path / "session1"), str(tmp_path / "session2")]

        table = homepage._widgets["session_status"].table.value
        assert table["Session"].tolist() == ["session1", "session2"]
        assert table["Run"].tolist() == ["1", "1"]
        assert re.fullmatch(r"✓ [A-Z][a-z]{2} \d{1,2}, \d\d:\d\d", table["Read Raw Data"][0])
        assert table["Read Raw Data"][1] == "–"
        assert table["Label Groups"].tolist() == ["–", "–"]
        assert table["Group Analysis"].tolist() == ["–", "–"]

    def test_finishing_a_step_updates_the_runs_it_worked_on(
        self, homepage, run_folders, tmp_path, monkeypatch, capture_periodic
    ):
        homepage._widgets["files_1"].value = [str(tmp_path / "session1"), str(tmp_path / "session2")]
        homepage._widgets["outputs_selector"].value = run_folders
        assert homepage._widgets["session_status"].table.value["Selected"].tolist() == ["✓", "✓"]

        monkeypatch.setattr(
            "guppy.orchestration.home.run_preprocess_step",
            lambda params: record_step_completion(folders=[run_folders[1]], step="preprocess"),
        )
        monkeypatch.setattr("guppy.orchestration.home.open_preprocess_view", lambda session_folders, params: None)
        homepage._hooks["onclickpreprocess"]()
        poll_until_stopped(capture_periodic)

        preprocess = homepage._widgets["session_status"].table.value["Preprocess"].tolist()
        assert preprocess[0] == "–"
        assert re.fullmatch(r"✓ [A-Z][a-z]{2} \d{1,2}, \d\d:\d\d", preprocess[1])


class TestStepsOffWhileAssigning:
    def test_assign_mode_turns_every_step_off(self, homepage):
        sidebar = homepage._widgets["sidebar"]

        homepage._widgets["parameter_mode"].value = "assign"

        assert sidebar.preprocess.disabled is True
        assert sidebar.psth_computation.disabled is True
        assert sidebar.export_nwb.disabled is True

    def test_leaving_assign_mode_turns_steps_back_on(self, homepage):
        sidebar = homepage._widgets["sidebar"]
        homepage._widgets["parameter_mode"].value = "assign"

        homepage._widgets["parameter_mode"].value = "assigned"

        assert sidebar.preprocess.disabled is False
        assert sidebar.psth_computation.disabled is False


class TestRunSteps2To4:
    def test_assign_mode_turns_the_button_off(self, homepage):
        homepage._widgets["parameter_mode"].value = "assign"

        assert homepage._widgets["sidebar"].run_steps_2_to_4.disabled is True

    def test_status_names_the_running_stage(self, homepage, selected_session, monkeypatch, capture_periodic):
        stage_set = threading.Event()
        release = threading.Event()

        def worker(params):
            progress.set_stage("Preprocess (2 of 4)")
            stage_set.set()
            release.wait(timeout=3)

        monkeypatch.setattr("guppy.orchestration.home.run_steps_2_to_4", worker)

        homepage._hooks["onclickRunSteps2To4"]()
        assert stage_set.wait(timeout=3), "worker thread did not run"
        capture_periodic["poll"]()
        message = homepage._widgets["statuses"]["run_steps_2_to_4"].message.object
        release.set()
        poll_until_stopped(capture_periodic)

        assert "Running Preprocess (2 of 4)…" in message

    def test_failure_notification_names_the_failed_stage(
        self, homepage, selected_session, monkeypatch, capture_periodic
    ):
        finished = threading.Event()

        def worker(params):
            progress.set_stage("PSTH Computation (4 of 4)")
            progress.fail("boom")
            finished.set()

        monkeypatch.setattr("guppy.orchestration.home.run_steps_2_to_4", worker)
        captured = []
        monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: captured.append(message))

        homepage._hooks["onclickRunSteps2To4"]()
        assert finished.wait(timeout=3), "worker thread did not run"
        poll_until_stopped(capture_periodic)

        assert captured == ["PSTH Computation (4 of 4): boom"]

    def test_summary_of_failures_is_not_named_after_the_last_stage(
        self, homepage, selected_session, monkeypatch, capture_periodic
    ):
        finished = threading.Event()

        def worker(params):
            progress.set_stage("PSTH Computation (4 of 4)")
            progress.set_stage(None)
            progress.fail("Run Steps 2–4: 1 of 2 session(s) failed a step.")
            finished.set()

        monkeypatch.setattr("guppy.orchestration.home.run_steps_2_to_4", worker)
        captured = []
        monkeypatch.setattr(pn.state.notifications, "error", lambda message, *, duration: captured.append(message))

        homepage._hooks["onclickRunSteps2To4"]()
        assert finished.wait(timeout=3), "worker thread did not run"
        poll_until_stopped(capture_periodic)

        assert captured == ["Run Steps 2–4: 1 of 2 session(s) failed a step."]

    def test_success_notifies_completion(self, homepage, selected_session, monkeypatch, capture_periodic):
        finished = threading.Event()
        monkeypatch.setattr("guppy.orchestration.home.run_steps_2_to_4", lambda params: finished.set())
        captured = []
        monkeypatch.setattr(pn.state.notifications, "success", lambda message: captured.append(message))

        homepage._hooks["onclickRunSteps2To4"]()
        assert finished.wait(timeout=3), "worker thread did not run"
        poll_until_stopped(capture_periodic)

        assert captured == ["Steps 2–4 complete for every selected run."]
