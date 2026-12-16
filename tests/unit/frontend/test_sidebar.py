import json
import re
from datetime import datetime
from pathlib import Path

import panel as pn
import pytest

from guppy.frontend.sidebar import STEP_NAMES, Sidebar
from guppy.frontend.step_status import StepStatus
from guppy.utils.completed_steps import COMPLETED_STEPS_FILENAME


def sidebar_position(objects, widget):
    """Index of the sidebar entry that is ``widget`` or the row holding it."""
    for index, item in enumerate(objects):
        if item is widget or (isinstance(item, pn.Row) and widget in item):
            return index
    return None


@pytest.fixture
def sidebar(panel_extension):
    """Build a BootstrapTemplate + Sidebar."""
    template = pn.template.BootstrapTemplate(title="Test")
    return Sidebar(template=template)


class TestSidebar:
    @pytest.mark.parametrize(
        "name",
        [
            "open_label_stores",
            "read_rawData",
            "preprocess",
            "psth_computation",
            "open_visualization",
            "open_metadata",
            "export_nwb",
        ],
    )
    def test_numbered_step_buttons_are_primary(self, sidebar, name):
        button = getattr(sidebar, name)
        assert isinstance(button, pn.widgets.Button), f"{name} is not a Button"
        assert button.button_type == "primary", f"{name} does not have primary type"
        assert button.width == 300, f"{name} does not have width 300"

    @pytest.mark.parametrize("name", ["import_custom_events", "select_artifact_windows", "remove_artifacts"])
    def test_optional_step_buttons_are_default(self, sidebar, name):
        """ "default" is this sidebar's vocabulary for an optional, unnumbered step."""
        button = getattr(sidebar, name)
        assert isinstance(button, pn.widgets.Button), f"{name} is not a Button"
        assert button.button_type == "default", f"{name} does not have default type"
        assert button.width == 300, f"{name} does not have width 300"

    def test_preprocess_step_no_longer_claims_to_remove_artifacts(self, sidebar):
        assert sidebar.preprocess.name == "Preprocess"
        assert sidebar.mark_down_preprocess.object == "**Step 3: Preprocess**"

    def test_every_step_has_a_status(self, sidebar):
        assert list(sidebar.statuses) == list(STEP_NAMES)
        assert all(isinstance(status, StepStatus) for status in sidebar.statuses.values())

    def test_only_background_steps_have_a_progress_bar(self, sidebar):
        with_progress = [name for name, status in sidebar.statuses.items() if status.progress is not None]
        assert with_progress == [
            "read_rawData",
            "preprocess",
            "remove_artifacts",
            "psth_computation",
            "run_steps_2_to_4",
            "group_analysis",
            "export_nwb",
        ]

    def test_attach_callbacks_triggers_function(self, sidebar):
        calls = []

        def on_label_stores(event=None):
            calls.append(event)

        sidebar.attach_callbacks({"open_label_stores": on_label_stores})
        sidebar.open_label_stores.clicks += 1

        assert len(calls) == 1

    def test_add_to_template_populates_sidebar(self, panel_extension):
        template = pn.template.BootstrapTemplate(title="Test")
        sidebar = Sidebar(template=template)
        sidebar.add_to_template()

        objects = template.sidebar.objects
        assert len(objects) == 3 * len(STEP_NAMES)
        for name in STEP_NAMES:
            # Each step is its label, then its button, then its status.
            index = objects.index(getattr(sidebar, name))
            assert objects[index + 1] is sidebar.statuses[name].layout

    def test_nwb_export_steps_follow_visualization(self, panel_extension):
        """Steps 6 and 7 close the pipeline: Step 5 -> Input Metadata -> Export to NWB."""
        template = pn.template.BootstrapTemplate(title="Test")
        sidebar = Sidebar(template=template)
        sidebar.add_to_template()

        objects = template.sidebar.objects
        assert (
            objects.index(sidebar.open_visualization)
            < objects.index(sidebar.open_metadata)
            < objects.index(sidebar.export_nwb)
        )

    def test_artifact_steps_sit_between_preprocess_and_psth(self, panel_extension):
        """The optional pair is positioned, not free-floating: Step 3 -> mark -> remove -> Step 4."""
        template = pn.template.BootstrapTemplate(title="Test")
        sidebar = Sidebar(template=template)
        sidebar.add_to_template()

        objects = template.sidebar.objects
        assert (
            sidebar_position(objects, sidebar.preprocess)
            < sidebar_position(objects, sidebar.select_artifact_windows)
            < sidebar_position(objects, sidebar.remove_artifacts)
            < sidebar_position(objects, sidebar.psth_computation)
        )

    def test_label_groups_sits_between_psth_and_group_analysis(self, panel_extension):
        template = pn.template.BootstrapTemplate(title="Test")
        sidebar = Sidebar(template=template)
        sidebar.add_to_template()

        objects = template.sidebar.objects
        assert (
            sidebar_position(objects, sidebar.psth_computation)
            < sidebar_position(objects, sidebar.label_groups)
            < sidebar_position(objects, sidebar.group_analysis)
        )

    def test_save_input_parameters_button_removed(self, sidebar):
        assert not hasattr(sidebar, "save_button")


class TestShowResults:
    @pytest.mark.parametrize("name", ["read_rawData", "preprocess", "remove_artifacts", "psth_computation"])
    def test_starts_hidden(self, sidebar, name):
        button = sidebar.results_buttons[name]
        assert button is sidebar.statuses[name].results_button
        assert button.name == "View Results"
        assert button.visible is False

    def test_a_click_calls_what_opens_the_results(self, sidebar):
        calls = []
        sidebar.show_results(button_name="preprocess", open_results=lambda: calls.append("preprocess"))

        sidebar.results_buttons["preprocess"].clicks += 1

        assert sidebar.results_buttons["preprocess"].visible is True
        assert calls == ["preprocess"]

    def test_a_click_calls_the_latest_opener(self, sidebar):
        calls = []
        sidebar.show_results(button_name="preprocess", open_results=lambda: calls.append("first run"))
        sidebar.show_results(button_name="preprocess", open_results=lambda: calls.append("second run"))

        sidebar.results_buttons["preprocess"].clicks += 1

        assert calls == ["second run"]

    def test_hides_again_without_an_opener(self, sidebar):
        sidebar.show_results(button_name="preprocess", open_results=lambda: None)

        sidebar.show_results(button_name="preprocess", open_results=None)

        assert sidebar.results_buttons["preprocess"].visible is False


def write_record(folder, record):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / COMPLETED_STEPS_FILENAME).open("w") as record_file:
        json.dump(record, record_file)


def status_text(sidebar, name):
    return re.sub(r"<[^>]+>", "", sidebar.statuses[name].message.object)


@pytest.fixture
def run_folders(tmp_path):
    first, second = tmp_path / "session1" / "output_1", tmp_path / "session2" / "output_1"
    write_record(
        first,
        {
            "label_stores": "2026-11-30T09:00:00+00:00",
            "read_raw_data": "2026-11-30T10:00:00+00:00",
            "preprocess": "2026-11-30T13:00:00+00:00",
            "psth": "2026-11-30T12:00:00+00:00",
        },
    )
    write_record(
        second,
        {
            "label_stores": "2026-11-30T09:00:00+00:00",
            "read_raw_data": "2026-11-30T10:00:00+00:00",
        },
    )
    return [str(first), str(second)]


class TestShowCompletedSteps:
    def test_shows_each_recorded_step_across_the_runs(self, sidebar, run_folders):
        sidebar.show_completed_steps(run_folders=run_folders)

        label_stores_finished_at = datetime.fromisoformat("2026-11-30T09:00:00+00:00").astimezone()
        assert status_text(sidebar, "open_label_stores") == (
            f"✓ Done {label_stores_finished_at:%b} {label_stores_finished_at.day} at {label_stores_finished_at:%H:%M}"
        )
        assert status_text(sidebar, "preprocess") == "Done for 1 of 2 runs"
        assert status_text(sidebar, "psth_computation") == "⚠ Out of date: Preprocess ran after it"
        assert status_text(sidebar, "remove_artifacts") == "Not run yet"
        assert status_text(sidebar, "export_nwb") == "Not run yet"

    def test_returns_each_recorded_steps_summary(self, sidebar, run_folders):
        summaries = sidebar.show_completed_steps(run_folders=run_folders)

        assert (summaries["read_rawData"].completed_count, summaries["read_rawData"].folder_count) == (2, 2)
        assert summaries["psth_computation"].newer_upstream_step == "preprocess"
        assert "open_visualization" not in summaries

    def test_leaves_unrecorded_steps_alone(self, sidebar, run_folders):
        sidebar.statuses["open_visualization"].set_opened()

        sidebar.show_completed_steps(run_folders=run_folders)

        assert re.fullmatch(r"✓ Opened at \d\d:\d\d", status_text(sidebar, "open_visualization"))

    def test_leaves_a_running_step_alone(self, sidebar, run_folders):
        sidebar.statuses["preprocess"].set_running()

        sidebar.show_completed_steps(run_folders=run_folders)

        assert status_text(sidebar, "preprocess") == "Running…"

    def test_group_steps_read_the_runs_they_cover(self, sidebar, run_folders):
        write_record(
            Path(run_folders[0]),
            {
                "label_stores": "2026-11-30T09:00:00+00:00",
                "read_raw_data": "2026-11-30T10:00:00+00:00",
                "preprocess": "2026-11-30T11:00:00+00:00",
                "psth": "2026-11-30T12:00:00+00:00",
                "group_analysis": "2026-11-30T12:30:00+00:00",
                "label_groups": "2026-11-30T13:00:00+00:00",
            },
        )

        sidebar.show_completed_steps(run_folders=run_folders)

        assert status_text(sidebar, "label_groups").startswith("Done for 1 of 2 runs")
        # The session table was edited after the groups were averaged.
        assert status_text(sidebar, "group_analysis") == "⚠ Out of date: Label Groups ran after it"
