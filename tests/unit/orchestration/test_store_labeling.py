import json
import shutil
import types
from pathlib import Path

import numpy as np
import panel as pn
import pytest

from guppy.extractors import NpmRecordingExtractor
from guppy.frontend.store_labeling_instructions import StoreLabelingInstructionsNPM
from guppy.orchestration.store_labeling import (
    _compute_npm_channel_previews,
    _fetchValues,
    _npm_params_to_persist,
    _save,
    build_store_labeling_template,
    build_store_labeling_templates,
    existing_run_name_options,
    first_free_run_name,
    group_sessions_by_store_signature,
    orchestrate_store_labeling_page,
    read_header,
    run_folders_by_name,
    save_store_labels_to_sessions,
)
from guppy.utils import page_links
from guppy.utils.completed_steps import read_completed_steps, record_step_completion
from guppy_test_data import STUBBED_TESTING_DATA

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_widget(value):
    """Return a lightweight mock Panel widget with only a .value attribute."""
    return types.SimpleNamespace(value=value)


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    """Redirect the store-label cache to tmp_path so _save never touches ~/.storesList.json."""
    monkeypatch.setattr(
        "guppy.orchestration.store_labeling.store_label_cache_path", lambda: tmp_path / ".storesList.json"
    )
    return tmp_path


# ---------------------------------------------------------------------------
# run_folders_by_name / first_free_run_name / existing_run_name_options
# ---------------------------------------------------------------------------


def _roots_for(session) -> dict[str, str]:
    """Input parameters pointing both roots at the session's parent.

    That is the self-contained configuration, where a session's runs sit inside it.
    """
    parent = str(Path(session).parent)
    return {"input_root_folder": parent, "output_root_folder": parent}


@pytest.fixture
def three_sessions(tmp_path):
    """Three empty sessions under one root, whose runs sit inside each session."""
    sessions = []
    for session_name in ("sessionA", "sessionB", "sessionC"):
        session = tmp_path / session_name
        session.mkdir()
        sessions.append(session)
    return sessions


def test_run_folders_by_name_maps_current_and_legacy_runs(tmp_path):
    session = tmp_path / "session1"
    session.mkdir()
    (session / "output_2").mkdir()
    (session / "session1_output_1").mkdir()

    result = run_folders_by_name(str(session), output_root_folder=str(tmp_path), input_root_folder=str(tmp_path))

    assert result == {"1": str(session / "session1_output_1"), "2": str(session / "output_2")}


def test_first_free_run_name_is_1_when_no_session_has_runs(three_sessions, tmp_path):
    result = first_free_run_name(
        session_folders=[str(session) for session in three_sessions],
        output_root_folder=str(tmp_path),
        input_root_folder=str(tmp_path),
    )

    assert result == "1"


def test_first_free_run_name_skips_names_used_in_any_session(three_sessions, tmp_path):
    session_a, session_b, _ = three_sessions
    (session_a / "output_1").mkdir()
    # A pre-2.0.0-beta4 folder occupies its run name too.
    (session_b / "sessionB_output_2").mkdir()

    result = first_free_run_name(
        session_folders=[str(session) for session in three_sessions],
        output_root_folder=str(tmp_path),
        input_root_folder=str(tmp_path),
    )

    assert result == "3"


def test_first_free_run_name_looks_in_the_output_root_folder(tmp_path):
    input_root_folder = tmp_path / "data"
    session = input_root_folder / "session1"
    session.mkdir(parents=True)
    output_root_folder = tmp_path / "derivatives"
    (output_root_folder / "session1" / "output_1").mkdir(parents=True)
    # Another session's run in the same output root must not shift this session's numbering.
    (output_root_folder / "otherSession" / "output_2").mkdir(parents=True)

    result = first_free_run_name(
        session_folders=[str(session)],
        output_root_folder=str(output_root_folder),
        input_root_folder=str(input_root_folder),
    )

    assert result == "2"


def test_existing_run_name_options_labels_a_single_session_by_folder_name(tmp_path):
    session = tmp_path / "my_session"
    session.mkdir()
    (session / "my_session_output_1").mkdir()
    (session / "output_filter_100").mkdir()

    result = existing_run_name_options(
        session_folders=[str(session)], output_root_folder=str(tmp_path), input_root_folder=str(tmp_path)
    )

    assert result == {"my_session_output_1": "1", "output_filter_100": "filter_100"}


def test_existing_run_name_options_counts_the_sessions_holding_each_run(three_sessions, tmp_path):
    session_a, session_b, _ = three_sessions
    (session_a / "output_1").mkdir()
    (session_a / "output_2").mkdir()
    (session_b / "output_1").mkdir()

    result = existing_run_name_options(
        session_folders=[str(session) for session in three_sessions],
        output_root_folder=str(tmp_path),
        input_root_folder=str(tmp_path),
    )

    assert result == {"output_1 (in 2 of 3 sessions)": "1", "output_2 (in 1 of 3 sessions)": "2"}


# ---------------------------------------------------------------------------
# _save
# ---------------------------------------------------------------------------


def test_save_writes_storeslist_csv(isolated_cache):
    select_location = str(isolated_cache / "session1_output_1")
    store_labeling_config = {
        "store_ids": ["Dv1A", "Dv2A", "PulA"],
        "store_labels": ["control_DMS", "signal_DMS", "event1"],
    }

    result = _save(
        store_labeling_config=store_labeling_config, select_location=select_location, overwrite_mode="create_new_file"
    )

    assert result == "#### No alerts !!"
    assert (Path(select_location) / "storesList.csv").exists()


def test_save_csv_content_matches_input(isolated_cache):
    select_location = str(isolated_cache / "session1_output_1")
    store_labeling_config = {
        "store_ids": ["Dv1A", "Dv2A", "PulA"],
        "store_labels": ["control_DMS", "signal_DMS", "event1"],
    }

    _save(
        store_labeling_config=store_labeling_config, select_location=select_location, overwrite_mode="create_new_file"
    )

    loaded = np.loadtxt(Path(select_location) / "storesList.csv", delimiter=",", dtype=str)
    np.testing.assert_array_equal(loaded[0], ["Dv1A", "Dv2A", "PulA"])
    np.testing.assert_array_equal(loaded[1], ["control_DMS", "signal_DMS", "event1"])


def test_save_returns_alert_when_shapes_mismatch(isolated_cache):
    select_location = str(isolated_cache / "session1_output_1")
    store_labeling_config = {
        "store_ids": ["Dv1A", "Dv2A"],
        "store_labels": ["control_DMS"],  # length mismatch
    }

    result = _save(
        store_labeling_config=store_labeling_config, select_location=select_location, overwrite_mode="create_new_file"
    )

    assert "Alert" in result
    # Both lengths should be reported in the alert
    assert "(2)" in result
    assert "(1)" in result


def test_save_returns_alert_when_empty_string_in_names(isolated_cache):
    select_location = str(isolated_cache / "session1_output_1")
    store_labeling_config = {
        "store_ids": ["Dv1A", "Dv2A"],
        "store_labels": ["control_DMS", ""],  # empty string at index 1
    }

    result = _save(
        store_labeling_config=store_labeling_config, select_location=select_location, overwrite_mode="create_new_file"
    )

    assert "Alert" in result
    # Alert should name the offending index and store_id
    assert "index 1" in result
    assert "Dv2A" in result


def test_save_returns_alert_listing_multiple_empty_indices(isolated_cache):
    select_location = str(isolated_cache / "session1_output_1")
    store_labeling_config = {
        "store_ids": ["Dv1A", "Dv2A", "Dv3A"],
        "store_labels": ["", "control_DMS", ""],
    }

    result = _save(
        store_labeling_config=store_labeling_config, select_location=select_location, overwrite_mode="create_new_file"
    )

    assert "Alert" in result
    # Multiple indices listed
    assert "[0, 2]" in result
    assert "Dv1A" in result
    assert "Dv3A" in result


def test_save_updates_cache_file(isolated_cache):
    select_location = str(isolated_cache / "session1_output_1")
    store_labeling_config = {
        "store_ids": ["Dv1A", "Dv2A"],
        "store_labels": ["control_DMS", "signal_DMS"],
    }

    _save(
        store_labeling_config=store_labeling_config, select_location=select_location, overwrite_mode="create_new_file"
    )

    cache_path = isolated_cache / ".storesList.json"
    assert cache_path.exists()
    with Path(cache_path).open() as file:
        cache = json.load(file)
    assert "Dv1A" in cache
    assert "control_DMS" in cache["Dv1A"]
    assert "Dv2A" in cache
    assert "signal_DMS" in cache["Dv2A"]


# ---------------------------------------------------------------------------
# _save — overwrite mode clears output directory
# ---------------------------------------------------------------------------


def test_save_overwrites_clears_all_files_in_existing_dir(isolated_cache):
    """When select_location already exists, all files are deleted before saving."""
    select_location = isolated_cache / "session1_output_1"
    select_location.mkdir()

    # Representative derived data files written by earlier pipeline steps.
    stale_files = ["signal_DMS.hdf5", "control_DMS.hdf5", "z_score_DMS.hdf5", "storesList.csv", "old_data.h5"]
    for filename in stale_files:
        (select_location / filename).write_bytes(b"stale")
    record_step_completion(folders=[str(select_location)], step="preprocess")

    store_labeling_config = {
        "store_ids": ["Dv3A", "Dv4A"],
        "store_labels": ["signal_NAc", "control_NAc"],
    }

    result = _save(
        store_labeling_config=store_labeling_config,
        select_location=str(select_location),
        overwrite_mode="over_write_file",
    )

    assert result == "#### No alerts !!"
    # Only the freshly written storesList.csv and the record of this save should remain.
    remaining = set([entry.name for entry in Path(str(select_location)).iterdir()])
    assert remaining == {"storesList.csv", "completed_steps.json"}, f"Found: {remaining}"
    assert list(read_completed_steps(folder=str(select_location))) == ["label_stores"]


def test_save_overwrites_removes_subdirectories(isolated_cache):
    """When select_location already exists, subdirectories are also removed."""
    select_location = isolated_cache / "session1_output_1"
    select_location.mkdir()

    subdir = select_location / "cross_correlation_output"
    subdir.mkdir()
    (subdir / "corr_event1.hdf5").write_bytes(b"stale")

    store_labeling_config = {
        "store_ids": ["Dv3A", "Dv4A"],
        "store_labels": ["signal_NAc", "control_NAc"],
    }

    _save(
        store_labeling_config=store_labeling_config,
        select_location=str(select_location),
        overwrite_mode="over_write_file",
    )

    assert not subdir.exists(), "Subdirectory should have been removed on overwrite"


def test_save_new_dir_creates_directory(isolated_cache):
    """When select_location does not exist, _save creates it (new mode, not overwrite)."""
    select_location = isolated_cache / "session1_output_1"
    assert not select_location.exists()

    store_labeling_config = {
        "store_ids": ["Dv1A"],
        "store_labels": ["signal_DMS"],
    }

    result = _save(
        store_labeling_config=store_labeling_config,
        select_location=str(select_location),
        overwrite_mode="create_new_file",
    )

    assert result == "#### No alerts !!"
    assert select_location.is_dir()


def test_save_create_mode_collision_returns_alert_and_preserves_directory(isolated_cache):
    """In create-new mode an existing run folder is never silently replaced."""
    select_location = isolated_cache / "session1_output_baseline"
    select_location.mkdir()
    (select_location / "precious.hdf5").write_bytes(b"precious")

    store_labeling_config = {
        "store_ids": ["Dv1A"],
        "store_labels": ["signal_DMS"],
    }

    result = _save(
        store_labeling_config=store_labeling_config,
        select_location=str(select_location),
        overwrite_mode="create_new_file",
    )

    assert "already exists" in result
    assert (select_location / "precious.hdf5").read_bytes() == b"precious"
    assert not (select_location / "storesList.csv").exists()


# ---------------------------------------------------------------------------
# _fetchValues
# ---------------------------------------------------------------------------


def _build_fetchValues_args(dropdown_values, textbox_values=None, control_refs=None, text_value=None):
    """Build the store_id_dropdowns, store_id_textboxes, store_id_control_refs, and text widget.

    ``control_refs`` maps a control store's key → the signal store's key it pairs with.
    """
    store_ids = list(dropdown_values.keys())
    textbox_values = textbox_values or {}
    control_refs = control_refs or {}
    store_id_dropdowns = {key: make_widget(dropdown_values[key]) for key in store_ids}
    store_id_textboxes = {key: make_widget(textbox_values.get(key, "")) for key in store_ids}
    store_id_control_refs = {key: make_widget(control_refs.get(key, "")) for key in store_ids}
    text = make_widget(text_value if text_value is not None else store_ids)
    return text, store_ids, store_id_dropdowns, store_id_textboxes, store_id_control_refs


def _fetch_isosbestic(*args, **kwargs):
    """Call _fetchValues with isosbestic_control=True (the configuration where pair checks apply)."""
    kwargs.setdefault("isosbestic_control", True)
    return _fetchValues(*args, **kwargs)


def test_fetchValues_returns_alert_when_store_ids_empty():
    text = make_widget([])
    result = _fetchValues(text, [], {}, {}, {}, {})
    assert "Alert" in result


def test_fetchValues_returns_alert_when_whitespace_in_signal_name():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv2A": "signal"},
        textbox_values={"Dv2A": "DMS region"},  # space in name
    )
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, {})
    assert "Alert" in result


def test_fetchValues_returns_alert_when_required_textbox_empty():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv2A": "signal"},
        textbox_values={"Dv2A": ""},  # empty name for required role
    )
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, {})
    assert "Alert" in result


def test_fetchValues_allows_underscore_in_recording_site_name():
    """Underscores in a recording-site name are now allowed (issue #383)."""
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv2A": "signal"},
        textbox_values={"Dv2A": "left_hemisphere"},
        text_value=["Dv2A"],
    )
    result_dict = {}
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, result_dict)
    assert result == "#### No alerts !!"
    assert result_dict["store_labels"] == ["signal_left_hemisphere"]


def test_fetchValues_returns_alert_when_control_has_no_signal_assigned():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv1A": "control"},
        control_refs={"Dv1A": ""},  # no signal selected
    )
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, {})
    assert "Alert" in result
    assert "control" in result.lower()


def test_fetchValues_control_inherits_referenced_signal_name():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv2A": "signal", "Dv1A": "control"},
        textbox_values={"Dv2A": "DMS"},
        control_refs={"Dv1A": "Dv2A"},
        text_value=["Dv2A", "Dv1A"],
    )
    result_dict = {}
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, result_dict)
    assert result == "#### No alerts !!"
    assert result_dict["store_labels"] == ["signal_DMS", "control_DMS"]


def test_fetchValues_control_inherits_underscore_signal_name():
    """A control pairs with a signal whose name contains underscores, with no double entry."""
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv2A": "signal", "Dv1A": "control"},
        textbox_values={"Dv2A": "d_ms"},
        control_refs={"Dv1A": "Dv2A"},
        text_value=["Dv2A", "Dv1A"],
    )
    result_dict = {}
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, result_dict)
    assert result == "#### No alerts !!"
    assert result_dict["store_labels"] == ["signal_d_ms", "control_d_ms"]


def test_fetchValues_valid_signal_entry_sets_correct_name():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv2A": "signal"},
        textbox_values={"Dv2A": "DMS"},
        text_value=["Dv2A"],
    )
    result_dict = {}
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, result_dict)
    assert result == "#### No alerts !!"
    assert result_dict["store_labels"] == ["signal_DMS"]


def test_fetchValues_valid_event_ttls_uses_textbox_value():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"PulA": "event TTLs"},
        textbox_values={"PulA": "lever_press"},
        text_value=["PulA"],
    )
    result_dict = {}
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, result_dict)
    assert result == "#### No alerts !!"
    assert result_dict["store_labels"] == ["lever_press"]


def test_fetchValues_non_standard_dropdown_uses_dropdown_value():
    """Dropdown values other than control/signal/event TTLs use the dropdown value directly."""
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"PulA": "exclude"},
        text_value=["PulA"],
    )
    result_dict = {}
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, result_dict)
    assert result == "#### No alerts !!"
    assert result_dict["store_labels"] == ["exclude"]


def test_fetchValues_returns_alert_when_duplicate_signal_names():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv3A": "signal", "Dv4A": "signal"},
        textbox_values={"Dv3A": "DMS", "Dv4A": "DMS"},
        text_value=["Dv3A", "Dv4A"],
    )
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, {})
    assert "Alert" in result
    assert "Duplicate signal" in result
    assert "DMS" in result


def test_fetchValues_returns_alert_when_two_controls_share_a_signal():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv2A": "signal", "Dv1A": "control", "Dv0A": "control"},
        textbox_values={"Dv2A": "DMS"},
        control_refs={"Dv1A": "Dv2A", "Dv0A": "Dv2A"},
        text_value=["Dv2A", "Dv1A", "Dv0A"],
    )
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, {})
    assert "Alert" in result
    assert "Duplicate" in result
    assert "control_DMS" in result


def test_fetchValues_returns_alert_when_duplicate_event_ttls():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"PulA": "event TTLs", "PulB": "event TTLs"},
        textbox_values={"PulA": "lever_press", "PulB": "lever_press"},
        text_value=["PulA", "PulB"],
    )
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, {})
    assert "Alert" in result
    assert "Duplicate" in result
    assert "lever_press" in result


def test_fetchValues_isosbestic_alert_when_signal_has_no_control():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv1A": "control", "Dv2A": "signal", "Dv3A": "signal"},
        textbox_values={"Dv2A": "DMS", "Dv3A": "NAc"},
        control_refs={"Dv1A": "Dv2A"},  # only DMS has a control
        text_value=["Dv1A", "Dv2A", "Dv3A"],
    )
    result = _fetch_isosbestic(text, store_ids, dropdowns, textboxes, control_refs, {})
    assert "Alert" in result
    assert "no control" in result
    assert "NAc" in result


def test_fetchValues_isosbestic_matched_pairs_pass():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv1A": "control", "Dv2A": "signal", "Dv3A": "control", "Dv4A": "signal"},
        textbox_values={"Dv2A": "DMS", "Dv4A": "NAc"},
        control_refs={"Dv1A": "Dv2A", "Dv3A": "Dv4A"},
        text_value=["Dv1A", "Dv2A", "Dv3A", "Dv4A"],
    )
    result_dict = {}
    result = _fetch_isosbestic(text, store_ids, dropdowns, textboxes, control_refs, result_dict)
    assert result == "#### No alerts !!"
    assert result_dict["store_labels"] == ["control_DMS", "signal_DMS", "control_NAc", "signal_NAc"]


def test_fetchValues_non_isosbestic_allows_signal_only():
    """When isosbestic_control is False, a signal without a matching control is valid."""
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv2A": "signal", "Dv3A": "signal"},
        textbox_values={"Dv2A": "DMS", "Dv3A": "NAc"},
        text_value=["Dv2A", "Dv3A"],
    )
    result_dict = {}
    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, result_dict, isosbestic_control=False)
    assert result == "#### No alerts !!"
    assert result_dict["store_labels"] == ["signal_DMS", "signal_NAc"]


def test_fetchValues_populates_store_ids_from_text_value():
    text_value = ["Dv2A", "Dv1A"]
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"Dv2A": "signal", "Dv1A": "control"},
        textbox_values={"Dv2A": "DMS"},
        control_refs={"Dv1A": "Dv2A"},
        text_value=text_value,
    )
    result_dict = {}
    _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, result_dict)
    assert result_dict["store_ids"] == text_value


# ---------------------------------------------------------------------------
# build_store_labeling_template on-click closures
# ---------------------------------------------------------------------------


class CapturingStoreLabelingSelector:
    """Minimal fake StoreLabelingSelector that captures on-click closures without rendering Panel."""

    def __init__(self, allnames):
        self.text = types.SimpleNamespace(value=[])
        self.callbacks = {}
        self.alert_message = None
        self.select_location_options = None
        self.change_widgets_value = None
        self.saved_message = None
        self.on_saved_calls = []
        self._literal_input_2 = {}
        self._cross_selector_value = []
        self._take_widgets = [[], []]
        self._select_location_value = None
        self.widget = types.SimpleNamespace()
        self.store_ids = []
        self.store_id_dropdowns = {}
        self.store_id_textboxes = {}
        self.store_id_control_refs = {}
        self.configure_store_ids_calls = []

    def set_select_location_options(self, options):
        self.select_location_options = options
        self._select_location_value = next(iter(options.values()), None)

    def set_alert_message(self, message):
        self.alert_message = message

    def get_literal_input_2(self):
        return self._literal_input_2

    def set_literal_input_2(self, store_labeling_config):
        self._literal_input_2 = store_labeling_config

    def get_take_widgets(self):
        return self._take_widgets

    def set_change_widgets(self, value):
        self.change_widgets_value = value

    def get_cross_selector(self):
        return self._cross_selector_value

    def get_select_location(self):
        return self._select_location_value

    def show_saved_message(self, message):
        self.saved_message = message

    def hide_saved_message(self):
        self.saved_message = None

    def attach_callbacks(self, button_name_to_onclick_fn):
        self.callbacks = button_name_to_onclick_fn

    def attach_overwrite_mode_watcher(self, callback):
        self.overwrite_mode_callback = callback

    def attach_run_name_watcher(self, callback):
        self.run_name_callback = callback

    def set_run_name(self, value):
        # Mirrors the real TextInput, whose value change fires the run-name watcher.
        self._run_name_value = value
        self.run_name_callback(types.SimpleNamespace(new=value))

    def get_run_name(self):
        return getattr(self, "_run_name_value", "")

    def get_overwrite_mode(self):
        return getattr(self, "_overwrite_mode_value", "create_new_file")

    def configure_store_ids(self, store_id_to_store_labels):
        self.configure_store_ids_calls.append(
            {"store_ids": list(self.store_ids), "store_id_to_store_labels": dict(store_id_to_store_labels)}
        )


class FakeStoreLabelingInstructions:
    def __init__(self, session_folders=None):
        self.widget = types.SimpleNamespace()


class FakeBootstrapTemplate:
    def __init__(self, title=""):
        self.main = types.SimpleNamespace(append=lambda item: None)


@pytest.fixture
def store_labeling_closures(tmp_path, monkeypatch, panel_extension):
    """Build build_store_labeling_template with faked UI; return (selector, folder_path).

    selector.callbacks maps button names to their on-click closure functions.
    """
    monkeypatch.setattr(
        "guppy.orchestration.store_labeling.store_label_cache_path", lambda: tmp_path / ".storesList.json"
    )

    folder = tmp_path / "my_session"
    folder.mkdir()

    captured_selector = None

    class TrackingSelector(CapturingStoreLabelingSelector):
        def __init__(self, allnames):
            super().__init__(allnames)
            nonlocal captured_selector
            captured_selector = self

    monkeypatch.setattr("guppy.orchestration.store_labeling.StoreLabelingSelector", TrackingSelector)
    monkeypatch.setattr("guppy.orchestration.store_labeling.StoreLabelingInstructions", FakeStoreLabelingInstructions)
    monkeypatch.setattr(pn.template, "BootstrapTemplate", FakeBootstrapTemplate)
    monkeypatch.setattr(pn, "Row", lambda *args, **kwargs: None)

    build_store_labeling_template(
        ["Dv1A", "Dv2A", "PulA"],
        [],
        [str(folder)],
        inputParameters=_roots_for(folder),
        on_saved=lambda: captured_selector.on_saved_calls.append(None),
    )

    return captured_selector, str(folder)


def test_build_fills_run_name_with_next_free_integer(store_labeling_closures):
    selector, _ = store_labeling_closures

    assert selector.get_run_name() == "1"


# ---------------------------------------------------------------------------
# overwrite_button_actions
# ---------------------------------------------------------------------------


def test_overwrite_button_actions_create_new_file_leaves_run_options_alone(store_labeling_closures):
    selector, _ = store_labeling_closures

    selector.overwrite_mode_callback(types.SimpleNamespace(new="create_new_file"))

    assert selector.select_location_options is None


def test_overwrite_button_actions_over_write_file_offers_existing_runs(store_labeling_closures):
    selector, folder_path = store_labeling_closures
    (Path(folder_path) / "output_1").mkdir()

    selector.overwrite_mode_callback(types.SimpleNamespace(new="over_write_file"))

    assert selector.select_location_options == {"output_1": "1"}


# ---------------------------------------------------------------------------
# run_name_input_changed
# ---------------------------------------------------------------------------


def test_run_name_input_changed_accepts_a_valid_run_name(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector.alert_message = "stale"

    selector.run_name_callback(types.SimpleNamespace(new="myrun"))

    assert selector.alert_message == "#### No alerts !!"


def test_run_name_input_changed_accepts_an_empty_run_name(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector.alert_message = "stale"

    selector.run_name_callback(types.SimpleNamespace(new=""))

    assert selector.alert_message == "#### No alerts !!"


def test_run_name_input_changed_invalid_run_name_sets_alert(store_labeling_closures):
    selector, _ = store_labeling_closures

    selector.run_name_callback(types.SimpleNamespace(new="bad/name"))

    assert "forbidden character" in selector.alert_message


# ---------------------------------------------------------------------------
# fetchValues (show_config_button)
# ---------------------------------------------------------------------------


def test_fetch_values_sets_alert_message_when_no_store_ids_configured(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector.store_ids = []

    selector.callbacks["show_config_button"](types.SimpleNamespace())

    assert "Alert" in selector.alert_message


def test_fetch_values_always_calls_set_literal_input_2(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector.store_ids = []

    selector.callbacks["show_config_button"](types.SimpleNamespace())

    # set_literal_input_2 must be called unconditionally (with an empty dict on alert path)
    assert selector._literal_input_2 == {}


def test_fetch_values_delegates_to_fetch_values_function(store_labeling_closures, monkeypatch):
    """fetchValues passes the selector's store_ids to _fetchValues and relays results to the selector."""
    selector, _ = store_labeling_closures
    selector.store_ids = ["Dv1A"]

    captured_args = {}

    def fake_fetch_values(text, store_ids, store_id_dropdowns, store_id_textboxes, store_labeling_config, **kwargs):
        captured_args["store_ids"] = list(store_ids)
        store_labeling_config["store_ids"] = store_ids
        store_labeling_config["store_labels"] = ["control_DMS"]
        return "#### No alerts !!"

    monkeypatch.setattr("guppy.orchestration.store_labeling._fetchValues", fake_fetch_values)

    selector.callbacks["show_config_button"](types.SimpleNamespace())

    assert captured_args["store_ids"] == ["Dv1A"]
    assert selector.alert_message == "#### No alerts !!"
    assert selector._literal_input_2["store_labels"] == ["control_DMS"]


# ---------------------------------------------------------------------------
# update_values (update_options button)
# ---------------------------------------------------------------------------


def test_update_values_sets_store_ids_from_cross_selector(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector._cross_selector_value = ["Dv1A", "Dv2A"]
    selector._take_widgets = [[], []]  # no repeated store_ids

    selector.callbacks["update_options"](types.SimpleNamespace())

    assert selector.change_widgets_value == ["Dv1A", "Dv2A"]


def test_update_values_includes_repeated_store_ids(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector._cross_selector_value = ["Dv2A"]
    selector._take_widgets = [["Dv1A"], [2]]  # Dv1A repeated twice

    selector.callbacks["update_options"](types.SimpleNamespace())

    assert selector.change_widgets_value == ["Dv2A", "Dv1A", "Dv1A"]


def test_update_values_calls_configure_store_ids_with_selected_store_ids(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector._cross_selector_value = ["Dv1A", "PulA"]
    selector._take_widgets = [[], []]

    selector.callbacks["update_options"](types.SimpleNamespace())

    assert len(selector.configure_store_ids_calls) == 1
    assert selector.configure_store_ids_calls[0]["store_ids"] == ["Dv1A", "PulA"]


def test_update_values_loads_store_ids_cache_when_json_file_exists(store_labeling_closures, tmp_path):
    selector, _ = store_labeling_closures
    selector._cross_selector_value = ["Dv1A"]
    selector._take_widgets = [[], []]

    cache = {"Dv1A": ["control_DMS"]}
    cache_file = tmp_path / ".storesList.json"
    with Path(cache_file).open("w") as f:
        json.dump(cache, f)

    selector.callbacks["update_options"](types.SimpleNamespace())

    assert selector.configure_store_ids_calls[0]["store_id_to_store_labels"] == cache


def test_update_values_passes_empty_cache_when_no_json_file_exists(store_labeling_closures, tmp_path):
    selector, _ = store_labeling_closures
    selector._cross_selector_value = ["Dv1A"]
    selector._take_widgets = [[], []]
    # Ensure no cache file exists
    cache_file = tmp_path / ".storesList.json"
    cache_file.unlink(missing_ok=True)

    selector.callbacks["update_options"](types.SimpleNamespace())

    assert selector.configure_store_ids_calls[0]["store_id_to_store_labels"] == {}


# ---------------------------------------------------------------------------
# save_button
# ---------------------------------------------------------------------------


def test_save_button_writes_storeslist_and_shows_saved_message(store_labeling_closures):
    selector, folder_path = store_labeling_closures
    run_folder = str(Path(folder_path) / "output_1")
    selector._literal_input_2 = {
        "store_ids": ["Dv1A", "Dv2A"],
        "store_labels": ["control_DMS", "signal_DMS"],
    }

    selector.callbacks["save"](None)

    assert selector.alert_message == "#### No alerts !!"
    assert selector.saved_message == f"Saved the store labels to <b>{run_folder}</b>."
    assert selector.on_saved_calls == [None]
    assert (Path(run_folder) / "storesList.csv").read_text().splitlines() == ["Dv1A,Dv2A", "control_DMS,signal_DMS"]


def test_save_button_with_an_empty_run_name_uses_the_next_free_integer(store_labeling_closures):
    selector, folder_path = store_labeling_closures
    (Path(folder_path) / "output_1").mkdir()
    selector._run_name_value = ""
    selector._literal_input_2 = {"store_ids": ["Dv1A"], "store_labels": ["control_DMS"]}

    selector.callbacks["save"](None)

    assert (Path(folder_path) / "output_2" / "storesList.csv").exists()


def test_save_button_sets_alert_on_mismatched_lengths(store_labeling_closures):
    selector, folder_path = store_labeling_closures
    selector._literal_input_2 = {
        "store_ids": ["Dv1A"],
        "store_labels": ["control_DMS", "signal_DMS"],  # length mismatch
    }

    selector.callbacks["save"](None)

    assert "is not equal" in selector.alert_message
    assert selector.saved_message is None
    assert selector.on_saved_calls == []
    assert not (Path(folder_path) / "output_1").exists()


def test_save_button_in_create_mode_keeps_an_existing_run(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector._literal_input_2 = {
        "store_ids": ["Dv1A", "Dv2A"],
        "store_labels": ["control_DMS", "signal_DMS"],
    }

    selector.callbacks["save"](None)
    # Saving again in create mode finds the run the first save made.
    selector.callbacks["save"](None)

    assert selector.alert_message == (
        "#### Alert !! \n Run '1' already exists in 1 of 1 session(s), so those were left unchanged. "
        "Choose Overwrite Existing Run to replace them:\n- my_session"
    )
    assert selector.saved_message is None
    assert selector.on_saved_calls == [None]


def test_save_button_in_overwrite_mode_replaces_the_picked_run(store_labeling_closures):
    selector, folder_path = store_labeling_closures
    run_folder = Path(folder_path) / "output_1"
    run_folder.mkdir()
    (run_folder / "stale.hdf5").write_bytes(b"stale")
    selector._overwrite_mode_value = "over_write_file"
    selector.overwrite_mode_callback(types.SimpleNamespace(new="over_write_file"))
    selector._literal_input_2 = {"store_ids": ["Dv1A"], "store_labels": ["control_DMS"]}

    selector.callbacks["save"](None)

    assert selector.alert_message == "#### No alerts !!"
    assert sorted(path.name for path in run_folder.iterdir()) == ["completed_steps.json", "storesList.csv"]


def test_save_button_in_overwrite_mode_without_runs_sets_alert(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector._overwrite_mode_value = "over_write_file"
    selector.overwrite_mode_callback(types.SimpleNamespace(new="over_write_file"))
    selector._literal_input_2 = {"store_ids": ["Dv1A"], "store_labels": ["control_DMS"]}

    selector.callbacks["save"](None)

    assert selector.alert_message == (
        "#### Alert !! \n None of these sessions has a run to overwrite. Choose Create New Run."
    )
    assert selector.on_saved_calls == []


# ---------------------------------------------------------------------------
# _compute_npm_channel_previews
# ---------------------------------------------------------------------------


def test_compute_npm_channel_previews_aligns_ragged_channel_lengths():
    # sampleData_NPM_4 interleaves unevenly: chod has one more sample than chev, so chod
    # borrows chev's (shorter) timestamps. The preview must align x/y to equal length,
    # otherwise hv.Curve raises a DataError in the Step-1 GUI.
    folder_path = Path(STUBBED_TESTING_DATA) / "npm" / "sampleData_NPM_4"
    input_parameters = {"noChannels": 2, **_roots_for(NPM_3_FOLDER)}

    # Confirm the ragged scenario is real: at least one channel stream has unequal
    # timestamps/data lengths, which is exactly what the alignment guards against.
    streams = NpmRecordingExtractor(folder_path, num_ch=2).decompose()
    ragged = [
        name
        for name, stream in streams.items()
        if "data" in stream and len(stream["timestamps"]) != len(stream["data"])
    ]
    assert ragged, "Expected at least one ragged chod/chpr channel in sampleData_NPM_4"

    previews = _compute_npm_channel_previews(input_parameters, folder_path)

    assert previews, "Expected chev/chod/chpr previews for an NPM session"
    for name, preview in previews.items():
        assert len(preview["x"]) == len(preview["y"]), f"Unequal x/y lengths for preview {name!r}"


# ---------------------------------------------------------------------------
# read_header: NPM defers discovery to the configuration form
# ---------------------------------------------------------------------------

NPM_3_FOLDER = Path(STUBBED_TESTING_DATA) / "npm" / "sampleData_NPM_3"


def test_read_header_npm_defers_discovery():
    # sampleData_NPM_3: file0 has multiple timestamp columns; file1 has multiple event TTLs.
    events, flags, npm_interactive = read_header({}, num_ch=2, folder_path=NPM_3_FOLDER)

    # NPM discovery is deferred to the confirm callback, so no NPM events are returned yet.
    assert events == []
    assert flags == []
    assert npm_interactive == {
        "multiple_event_ttls": [False, True],
        "timestamp_column_options": ["SystemTimestamp", "ComputerTimestamp"],
    }


# ---------------------------------------------------------------------------
# build_store_labeling_template: save controls on the real page
# ---------------------------------------------------------------------------


def test_build_template_run_name_skips_existing_runs(panel_extension, tmp_path):
    session = tmp_path / "my_session"
    session.mkdir()
    (session / "my_session_output_1").mkdir()

    selector = build_store_labeling_template(
        ["Dv1A"], [], [str(session)], inputParameters=_roots_for(session)
    )._widgets["selector"]

    assert selector.run_name.value == "2"


def test_build_template_overwrite_mode_offers_existing_runs_by_folder_name(panel_extension, tmp_path):
    session = tmp_path / "my_session"
    session.mkdir()
    (session / "my_session_output_1").mkdir()
    (session / "my_session_output_filter_100").mkdir()
    selector = build_store_labeling_template(
        ["Dv1A"], [], [str(session)], inputParameters=_roots_for(session)
    )._widgets["selector"]

    selector.overwrite_mode.value = "over_write_file"

    assert selector.select_location.options == {
        "my_session_output_1": "1",
        "my_session_output_filter_100": "filter_100",
    }
    assert selector.select_location.value == "1"
    assert selector.select_location.visible is True
    assert selector.run_name.visible is False


class TestStoreLabelingPageForSeveralSessions:
    """One page saving the same store labels to every session it labels."""

    @pytest.fixture
    def template(self, panel_extension, isolated_cache, three_sessions):
        session_a, _, _ = three_sessions
        existing_run_folder = session_a / "output_1"
        existing_run_folder.mkdir()
        (existing_run_folder / "stale.hdf5").write_bytes(b"stale")
        template = build_store_labeling_template(
            ["Dv1A", "Dv2A"],
            [],
            [str(session) for session in three_sessions],
            inputParameters=_roots_for(session_a),
        )
        template._widgets["selector"].set_literal_input_2(
            {"store_ids": ["Dv1A", "Dv2A"], "store_labels": ["control_DMS", "signal_DMS"]}
        )
        return template

    def test_run_name_is_free_in_every_session(self, template):
        assert template._widgets["selector"].run_name.value == "2"

    def test_overwrite_picker_counts_the_sessions_holding_each_run(self, template):
        selector = template._widgets["selector"]

        selector.overwrite_mode.value = "over_write_file"

        assert selector.select_location.options == {"output_1 (in 1 of 3 sessions)": "1"}

    def test_create_writes_the_run_where_missing_and_keeps_it_where_present(self, template, three_sessions):
        session_a, session_b, session_c = three_sessions
        selector = template._widgets["selector"]
        selector.run_name.value = "1"

        template._hooks["save_button"]()

        for session in (session_b, session_c):
            stores_list = session / "output_1" / "storesList.csv"
            assert stores_list.read_text().splitlines() == ["Dv1A,Dv2A", "control_DMS,signal_DMS"]
        assert sorted(path.name for path in (session_a / "output_1").iterdir()) == ["stale.hdf5"]
        assert selector.alert.object == (
            "#### Alert !! \n Run '1' already exists in 1 of 3 session(s), so those were left unchanged. "
            "Choose Overwrite Existing Run to replace them:\n- sessionA"
        )

    def test_overwrite_replaces_the_run_where_present_and_creates_it_where_missing(self, template, three_sessions):
        selector = template._widgets["selector"]
        selector.overwrite_mode.value = "over_write_file"
        selector.select_location.value = "1"

        template._hooks["save_button"]()

        for session in three_sessions:
            stores_list = session / "output_1" / "storesList.csv"
            assert stores_list.read_text().splitlines() == ["Dv1A,Dv2A", "control_DMS,signal_DMS"]
        assert not (three_sessions[0] / "output_1" / "stale.hdf5").exists()
        assert selector.alert.visible is False
        assert selector.select_location.options == {"output_1 (in 3 of 3 sessions)": "1"}


# ---------------------------------------------------------------------------
# build_store_labeling_template: NPM confirm callback
# ---------------------------------------------------------------------------


def test_build_template_npm_interactive_uses_npm_instructions(panel_extension):
    input_parameters = {"noChannels": 2, **_roots_for(NPM_3_FOLDER)}
    _, _, npm_interactive = read_header(input_parameters, num_ch=2, folder_path=NPM_3_FOLDER)

    template = build_store_labeling_template(
        [], [], [str(NPM_3_FOLDER)], inputParameters=input_parameters, npm_interactive=npm_interactive
    )

    instructions = template._widgets["instructions"]
    assert isinstance(instructions, StoreLabelingInstructionsNPM)
    assert instructions.confirm_button is not None


def test_confirm_npm_configuration_writes_params_and_populates_page(panel_extension):
    input_parameters = {"noChannels": 2, **_roots_for(NPM_3_FOLDER)}
    _, _, npm_interactive = read_header(input_parameters, num_ch=2, folder_path=NPM_3_FOLDER)

    template = build_store_labeling_template(
        [], [], [str(NPM_3_FOLDER)], inputParameters=input_parameters, npm_interactive=npm_interactive
    )
    instructions = template._widgets["instructions"]
    selector = template._widgets["selector"]

    # The session offers two timestamp columns; file1 gets a split-events checkbox.
    instructions.timestamp_column_select.value = "ComputerTimestamp"
    instructions.time_unit_select.value = "milliseconds"
    instructions.split_event_checkboxes[1].value = True

    template._hooks["confirm_npm_configuration"]()

    assert input_parameters["npm_split_events"] == [False, True]
    assert input_parameters["npm_time_unit"] == "milliseconds"
    assert input_parameters["npm_timestamp_column_name"] == "ComputerTimestamp"

    # Discovery ran and populated the store selector with the derived NPM store_ids.
    assert "file0_chod3" in selector.cross_selector.options
    assert "event3" in selector.cross_selector.options
    assert selector.cross_selector.options == selector.multi_choice.options

    # Preview plot is rendered after confirmation.
    assert instructions.plot_select is not None
    assert instructions.plot_select.options


# ---------------------------------------------------------------------------
# _npm_params_to_persist
# ---------------------------------------------------------------------------


def test_npm_params_to_persist_records_the_unit_that_will_be_applied():
    # An unset unit must not be persisted as-is: .npm_params.json is the only record of
    # the unit a run was read with, so it states the resolved value (issue #411).
    npm_params = _npm_params_to_persist({"npm_split_events": [True, False], "noChannels": 2})

    assert npm_params == {
        "npm_split_events": [True, False],
        "npm_time_unit": "seconds",
        "npm_timestamp_column_name": None,
        "noChannels": 2,
    }


def test_npm_params_to_persist_keeps_an_explicit_unit():
    npm_params = _npm_params_to_persist(
        {
            "npm_split_events": None,
            "npm_time_unit": "milliseconds",
            "npm_timestamp_column_name": "ComputerTimestamp",
            "noChannels": 3,
        }
    )

    assert npm_params == {
        "npm_split_events": None,
        "npm_time_unit": "milliseconds",
        "npm_timestamp_column_name": "ComputerTimestamp",
        "noChannels": 3,
    }


def test_fetchValues_prefixes_behavioral_covariate_labels():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"akinesia": "behavioral covariate"},
        textbox_values={"akinesia": "akinesia"},
        text_value=["akinesia"],
    )
    result_dict = {}

    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, result_dict)

    assert "Alert" not in result
    assert result_dict["store_labels"] == ["covariate_akinesia"]


def test_fetchValues_returns_alert_when_covariate_name_empty():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"akinesia": "behavioral covariate"},
        textbox_values={"akinesia": ""},
    )

    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, {})

    assert "Alert" in result


def test_fetchValues_returns_alert_when_whitespace_in_covariate_name():
    text, store_ids, dropdowns, textboxes, control_refs = _build_fetchValues_args(
        dropdown_values={"akinesia": "behavioral covariate"},
        textbox_values={"akinesia": "akinesia severity"},
    )

    result = _fetchValues(text, store_ids, dropdowns, textboxes, control_refs, {})

    assert "Alert" in result


# ---------------------------------------------------------------------------
# group_sessions_by_store_signature / orchestrate_store_labeling_page
# ---------------------------------------------------------------------------


def test_group_sessions_by_store_signature_groups_matching_store_ids_and_flags():
    headers = {
        "/data/mouse_01": (["Dv1A", "Dv2A", "PrtN"], [], None),
        "/data/mouse_02": (["Dv2A", "Dv1A", "PrtN"], [], None),
        "/data/mouse_03": (["Dv1A", "Dv2A"], [], None),
        "/data/mouse_04": (["Dv1A", "Dv2A", "PrtN"], ["data_np"], None),
    }

    groups = group_sessions_by_store_signature(headers=headers)

    assert groups == [["/data/mouse_01", "/data/mouse_02"], ["/data/mouse_03"], ["/data/mouse_04"]]


@pytest.fixture
def npm_sessions(tmp_path):
    """Two copies of sampleData_NPM_3, a third whose TTL file never fires code 3, and sampleData_NPM_4."""
    npm_folder = Path(STUBBED_TESTING_DATA) / "npm"
    for session_name in ("npm_3_copy_1", "npm_3_copy_2", "npm_3_without_code_3"):
        shutil.copytree(npm_folder / "sampleData_NPM_3", tmp_path / session_name)
    ttls_path = tmp_path / "npm_3_without_code_3" / "ttls.csv"
    ttls_path.write_text(ttls_path.read_text().replace(",3\n", ",2\n"))
    shutil.copytree(npm_folder / "sampleData_NPM_4", tmp_path / "npm_4")
    return [
        str(tmp_path / session_name)
        for session_name in ("npm_3_copy_1", "npm_3_without_code_3", "npm_3_copy_2", "npm_4")
    ]


def test_group_sessions_by_store_signature_separates_npm_sessions_by_ttl_codes(npm_sessions):
    headers = {session: read_header({}, num_ch=2, folder_path=session) for session in npm_sessions}

    groups = group_sessions_by_store_signature(headers=headers)

    copy_1, without_code_3, copy_2, npm_4 = npm_sessions
    assert groups == [[copy_1, copy_2], [without_code_3], [npm_4]]


def test_orchestrate_store_labeling_page_offers_one_page_per_store_signature(panel_extension, tmp_path):
    csv_folder = Path(str(STUBBED_TESTING_DATA)) / "csv"
    for session_name in ("sample_data_csv_1", "sample_data_csv_1_copy"):
        shutil.copytree(csv_folder / "sample_data_csv_1", tmp_path / session_name)
    shutil.copytree(csv_folder / "sample_data_csv_covariate_1", tmp_path / "sample_data_csv_covariate_1")
    input_parameters = {
        "session_folders": [
            str(tmp_path / "sample_data_csv_1"),
            str(tmp_path / "sample_data_csv_covariate_1"),
            str(tmp_path / "sample_data_csv_1_copy"),
        ],
        "abspath": tmp_path,
        "input_root_folder": str(tmp_path),
        "output_root_folder": str(tmp_path),
        "isosbestic_control": True,
        "noChannels": 2,
    }

    with page_links.collect() as pages:
        orchestrate_store_labeling_page(input_parameters)

    assert [page.name for page in pages] == ["sample_data_csv_1 and 1 more", "sample_data_csv_covariate_1"]
    (layout,) = pages[0].content
    assert isinstance(layout, pn.FlexBox)


def test_build_store_labeling_templates_gives_each_page_its_own_npm_configuration(panel_extension, npm_sessions):
    copy_1, without_code_3, copy_2, _ = npm_sessions
    input_parameters = {
        "session_folders": [copy_1, without_code_3, copy_2],
        **_roots_for(copy_1),
        "isosbestic_control": True,
        "noChannels": 2,
    }
    first_page, second_page = build_store_labeling_templates(input_parameters)
    first_page._widgets["instructions"].split_event_checkboxes[1].value = True

    first_page._hooks["confirm_npm_configuration"]()
    second_page._hooks["confirm_npm_configuration"]()

    assert first_page._session_folders == [copy_1, copy_2]
    assert "event3" in first_page._widgets["selector"].cross_selector.options
    assert "event0" in second_page._widgets["selector"].cross_selector.options
    assert "npm_split_events" not in input_parameters


# ---------------------------------------------------------------------------
# save_store_labels_to_sessions
# ---------------------------------------------------------------------------


class TestSaveStoreLabelsToSessions:
    @pytest.fixture
    def store_labeling_config(self):
        return {"store_ids": ["Dv1A", "Dv2A"], "store_labels": ["control_DMS", "signal_DMS"]}

    @pytest.fixture
    def save_kwargs(self, isolated_cache, three_sessions, store_labeling_config):
        return {
            "store_labeling_config": store_labeling_config,
            "run_name": "1",
            "session_folders": [str(session) for session in three_sessions],
            **_roots_for(three_sessions[0]),
        }

    def test_create_writes_every_session_without_the_run(self, save_kwargs, three_sessions):
        saved_run_folders, kept_sessions, alert_message = save_store_labels_to_sessions(
            overwrite_mode="create_new_file", **save_kwargs
        )

        assert saved_run_folders == [str(session / "output_1") for session in three_sessions]
        assert kept_sessions == []
        assert alert_message == "#### No alerts !!"
        stores_list = (three_sessions[1] / "output_1" / "storesList.csv").read_text()
        assert stores_list.splitlines() == ["Dv1A,Dv2A", "control_DMS,signal_DMS"]

    def test_create_keeps_a_session_that_has_the_run(self, save_kwargs, three_sessions):
        session_a, session_b, session_c = three_sessions
        (session_a / "output_1").mkdir()

        saved_run_folders, kept_sessions, _ = save_store_labels_to_sessions(
            overwrite_mode="create_new_file", **save_kwargs
        )

        assert saved_run_folders == [str(session_b / "output_1"), str(session_c / "output_1")]
        assert kept_sessions == [str(session_a)]
        assert list((session_a / "output_1").iterdir()) == []

    def test_overwrite_replaces_a_legacy_run_in_place(self, save_kwargs, three_sessions):
        session_a, session_b, session_c = three_sessions
        legacy_run_folder = session_a / "sessionA_output_1"
        legacy_run_folder.mkdir()
        (legacy_run_folder / "stale.hdf5").write_bytes(b"stale")

        saved_run_folders, kept_sessions, _ = save_store_labels_to_sessions(
            overwrite_mode="over_write_file", **save_kwargs
        )

        assert saved_run_folders == [
            str(legacy_run_folder),
            str(session_b / "output_1"),
            str(session_c / "output_1"),
        ]
        assert kept_sessions == []
        assert sorted(path.name for path in legacy_run_folder.iterdir()) == ["completed_steps.json", "storesList.csv"]

    def test_an_invalid_labeling_writes_nothing(self, save_kwargs, three_sessions):
        save_kwargs["store_labeling_config"] = {"store_ids": ["Dv1A"], "store_labels": ["control_DMS", "signal_DMS"]}

        saved_run_folders, kept_sessions, alert_message = save_store_labels_to_sessions(
            overwrite_mode="create_new_file", **save_kwargs
        )

        assert saved_run_folders == []
        assert kept_sessions == []
        assert alert_message == (
            "#### Alert !! \n Length of list store_ids (1) and store_labels (2) is not equal; "
            "each store_id must be paired with exactly one store label."
        )
        assert not any((session / "output_1").exists() for session in three_sessions)

    def test_npm_params_are_written_beside_each_stores_list(self, save_kwargs, three_sessions):
        npm_params = {
            "npm_split_events": [False, True],
            "npm_time_unit": "seconds",
            "npm_timestamp_column_name": None,
            "noChannels": 2,
        }

        save_store_labels_to_sessions(overwrite_mode="create_new_file", npm_params=npm_params, **save_kwargs)

        for session in three_sessions:
            assert json.loads((session / "output_1" / ".npm_params.json").read_text()) == npm_params


def test_build_template_titles_the_page_label_stores(panel_extension, tmp_path):
    session = tmp_path / "my_session"
    session.mkdir()

    template = build_store_labeling_template(["Dv1A"], [], [str(session)], inputParameters=_roots_for(session))

    assert template.title == "Label Stores"
