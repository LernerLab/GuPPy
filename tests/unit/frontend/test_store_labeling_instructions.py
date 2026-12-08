import holoviews as hv
import numpy as np
import pytest

from guppy.extractors.npm_recording_extractor import DEFAULT_NUM_CHANNELS
from guppy.frontend.store_labeling_instructions import (
    SESSION_LIST_STYLE,
    StoreLabelingInstructions,
    StoreLabelingInstructionsNPM,
)


class TestStoreLabelingInstructions:
    def test_heading_names_a_single_session(self, panel_extension, tmp_path):
        instructions = StoreLabelingInstructions(session_folders=[str(tmp_path / "my_session")])
        (heading,) = instructions.heading.objects
        assert heading.object == "# my_session"

    def test_heading_counts_a_few_sessions_and_names_them_all(self, panel_extension, tmp_path):
        instructions = StoreLabelingInstructions(
            session_folders=[str(tmp_path / "mouse_01"), str(tmp_path / "mouse_02"), str(tmp_path / "mouse_03")]
        )
        heading, session_list = instructions.heading.objects
        assert heading.object == "# 3 Sessions"
        assert (
            session_list.object == SESSION_LIST_STYLE + '<div class="session-list">mouse_01, mouse_02, mouse_03</div>'
        )

    def test_heading_previews_many_sessions_behind_a_show_all_toggle(self, panel_extension, tmp_path):
        session_names = ["mouse_01", "mouse_02", "mouse_03", "mouse_04", "mouse_05", "mouse_06"]
        instructions = StoreLabelingInstructions(session_folders=[str(tmp_path / name) for name in session_names])
        heading, session_list = instructions.heading.objects
        assert heading.object == "# 6 Sessions"
        assert session_list.object == SESSION_LIST_STYLE + (
            '<details class="session-list"><summary>'
            '<span class="preview">mouse_01, mouse_02, mouse_03, mouse_04, and 2 more</span>'
            '<span class="toggle"><span class="closed">Show all</span><span class="opened">Hide</span></span>'
            "</summary><p>mouse_01, mouse_02, mouse_03, mouse_04, mouse_05, mouse_06</p></details>"
        )

    def test_markdown_contains_select_stores_text(self, panel_extension, tmp_path):
        instructions = StoreLabelingInstructions(session_folders=[str(tmp_path / "session")])
        assert "Select Stores" in instructions.mark_down.object


class TestStoreLabelingInstructionsNPM:
    @staticmethod
    def _preview():
        """Return an in-memory channel preview ({"x", "y"} arrays)."""
        timestamps = np.linspace(0, 10, 50)
        return {"x": timestamps, "y": np.sin(timestamps)}

    @pytest.fixture
    def one_file_instructions(self, tmp_path, panel_extension):
        return StoreLabelingInstructionsNPM(
            session_folders=[str(tmp_path / "npm_session")],
            channel_previews={"chev1": self._preview()},
        )

    @pytest.fixture
    def two_file_instructions(self, tmp_path, panel_extension):
        return StoreLabelingInstructionsNPM(
            session_folders=[str(tmp_path / "npm_session")],
            channel_previews={"chev1": self._preview(), "chev2": self._preview()},
        )

    def test_plot_select_options_match_basenames(self, two_file_instructions):
        expected_basenames = sorted(["chev1", "chev2"])
        actual_options = sorted(two_file_instructions.plot_select.options)
        assert actual_options == expected_basenames

    def test_make_plot_returns_hv_curve(self, one_file_instructions):
        plot = one_file_instructions._make_plot("chev1")
        assert isinstance(plot, hv.Curve)

    def test_plot_select_change_updates_plot_pane(self, two_file_instructions):
        original_plot = two_file_instructions.plot_pane.object
        other_key = [
            key for key in two_file_instructions.plot_select.options if key != two_file_instructions.plot_select.value
        ][0]
        two_file_instructions.plot_select.value = other_key
        assert two_file_instructions.plot_pane.object is not original_plot


class TestStoreLabelingInstructionsNPMConfigForm:
    """The on-page NPM configuration form (split-events and timestamp column/unit)."""

    @pytest.fixture
    def config_form(self, tmp_path, panel_extension):
        # File 0 encodes multiple event TTLs and so needs a split-events checkbox; file 1 does
        # not. The session's files offer two timestamp columns, so a column selector is built.
        return StoreLabelingInstructionsNPM(
            session_folders=[str(tmp_path / "npm_session")],
            channel_previews={},
            multiple_event_ttls=[True, False],
            timestamp_column_options=["Timestamp", "ComputerTimestamp"],
        )

    @pytest.fixture
    def single_column_config_form(self, tmp_path, panel_extension):
        """A session whose files offer one timestamp column — nothing to disambiguate."""
        return StoreLabelingInstructionsNPM(
            session_folders=[str(tmp_path / "npm_session")],
            channel_previews={},
            multiple_event_ttls=[False, False],
            timestamp_column_options=["Timestamp"],
        )

    def test_confirm_button_created_in_interactive_mode(self, config_form):
        assert config_form.confirm_button is not None

    def test_split_event_checkbox_only_created_for_files_that_need_it(self, config_form):
        assert set(config_form.split_event_checkboxes.keys()) == {0}

    def test_column_select_offers_the_session_columns(self, config_form):
        assert config_form.timestamp_column_select.options == ["Timestamp", "ComputerTimestamp"]

    def test_unit_select_is_built_once_for_the_session(self, config_form):
        assert config_form.time_unit_select.options == {
            "Seconds": "seconds",
            "Milliseconds": "milliseconds",
            "Microseconds": "microseconds",
        }
        assert config_form.time_unit_select.value == "seconds"

    def test_column_select_omitted_when_only_one_column_is_offered(self, single_column_config_form):
        # A dropdown with a single possible answer is not a question worth asking.
        assert single_column_config_form.timestamp_column_select is None
        # The unit is still asked: no timestamp column names on it either way.
        assert single_column_config_form.time_unit_select is not None

    def test_get_npm_split_events_defaults_false_for_non_multiple(self, config_form):
        # File 0 checkbox unchecked -> False; file 1 has no checkbox -> False.
        assert config_form.get_npm_split_events() == [False, False]

    def test_get_npm_split_events_reflects_checkbox(self, config_form):
        config_form.split_event_checkboxes[0].value = True
        assert config_form.get_npm_split_events() == [True, False]

    def test_get_timestamp_configuration_uses_defaults(self, config_form):
        npm_time_unit, npm_timestamp_column_name = config_form.get_timestamp_configuration()
        assert npm_time_unit == "seconds"
        assert npm_timestamp_column_name == "Timestamp"

    def test_get_timestamp_configuration_reflects_selections(self, config_form):
        config_form.timestamp_column_select.value = "ComputerTimestamp"
        config_form.time_unit_select.value = "milliseconds"
        assert config_form.get_timestamp_configuration() == ("milliseconds", "ComputerTimestamp")

    def test_channel_count_defaults_to_the_extractor_default(self, config_form):
        assert config_form.get_number_of_channels() == DEFAULT_NUM_CHANNELS

    def test_channel_count_reflects_the_input(self, config_form):
        config_form.num_channels_input.value = 3

        assert config_form.get_number_of_channels() == 3

    def test_channel_count_input_is_absent_outside_interactive_mode(self, tmp_path, panel_extension):
        # Without multiple_event_ttls there is no configuration form to put it in.
        instructions = StoreLabelingInstructionsNPM(
            session_folders=[str(tmp_path / "npm_session")],
            channel_previews={},
        )

        assert instructions.num_channels_input is None

    def test_get_timestamp_configuration_without_column_select(self, single_column_config_form):
        single_column_config_form.time_unit_select.value = "milliseconds"
        assert single_column_config_form.get_timestamp_configuration() == ("milliseconds", None)

    def test_set_channel_previews_populates_plot_after_confirm(self, config_form):
        assert config_form.plot_select is None
        config_form.set_channel_previews(
            channel_previews={"chev1": {"x": np.array([0.0, 1.0]), "y": np.array([2.0, 3.0])}}
        )
        assert config_form.plot_select.options == ["chev1"]
        assert isinstance(config_form._make_plot("chev1"), hv.Curve)

    def test_non_interactive_mode_has_no_confirm_button(self, tmp_path, panel_extension):
        instructions = StoreLabelingInstructionsNPM(
            session_folders=[str(tmp_path / "npm_session")],
            channel_previews={"chev1": {"x": np.array([0.0, 1.0]), "y": np.array([2.0, 3.0])}},
        )
        assert instructions.confirm_button is None
        assert instructions.plot_select.options == ["chev1"]
