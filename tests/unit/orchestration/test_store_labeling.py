import json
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
    orchestrate_store_labeling_page,
    read_header,
    save_store_labels_to_sessions,
    show_dir,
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
# show_dir
# ---------------------------------------------------------------------------


def _roots_for(session) -> dict[str, str]:
    """Input parameters pointing both roots at the session's parent.

    That is the self-contained configuration, where a session's runs sit inside it.
    """
    parent = str(Path(session).parent)
    return {"input_root_folder": parent, "output_root_folder": parent}


def test_show_dir_returns_output_1_when_no_existing_dirs(tmp_path):
    session = tmp_path / "session1"
    session.mkdir()

    result = show_dir(str(session), output_root_folder=str(tmp_path), input_root_folder=str(tmp_path))

    assert result == str(session / "output_1")


def test_show_dir_returns_output_3_when_output_1_and_2_exist(tmp_path):
    session = tmp_path / "session1"
    session.mkdir()
    (session / "session1_output_1").mkdir()
    (session / "session1_output_2").mkdir()

    result = show_dir(str(session), output_root_folder=str(tmp_path), input_root_folder=str(tmp_path))

    # The pre-2.0.0-beta4 folders occupy run names 1 and 2, so the next free name is 3.
    assert result == str(session / "output_3")


def test_show_dir_sequential_numbering_no_gap_filling(tmp_path):
    """show_dir counts up from 1; if only run 1 exists it returns run 2."""
    session = tmp_path / "session1"
    session.mkdir()
    (session / "output_1").mkdir()

    result = show_dir(str(session), output_root_folder=str(tmp_path), input_root_folder=str(tmp_path))

    assert result == str(session / "output_2")


def test_show_dir_with_explicit_run_name_returns_named_path(tmp_path):
    session = tmp_path / "session1"
    session.mkdir()

    result = show_dir(
        str(session), run_name="strict", output_root_folder=str(tmp_path), input_root_folder=str(tmp_path)
    )

    assert result == str(session / "output_strict")
    assert not Path(result).exists()


def test_show_dir_numbers_runs_in_the_output_root_folder(tmp_path):
    input_root_folder = tmp_path / "data"
    session = input_root_folder / "session1"
    session.mkdir(parents=True)
    output_base = tmp_path / "derivatives"
    (output_base / "session1" / "output_1").mkdir(parents=True)
    # Another session's run in the same base directory must not shift this session's numbering.
    (output_base / "otherSession" / "output_2").mkdir(parents=True)

    result = show_dir(str(session), output_root_folder=str(output_base), input_root_folder=str(input_root_folder))

    assert result == str(output_base / "session1" / "output_2")


def test_show_dir_with_explicit_run_name_in_the_output_root_folder(tmp_path):
    input_root_folder = tmp_path / "data"
    session = input_root_folder / "session1"
    session.mkdir(parents=True)
    output_base = tmp_path / "derivatives"

    result = show_dir(
        str(session), run_name="strict", output_root_folder=str(output_base), input_root_folder=str(input_root_folder)
    )

    assert result == str(output_base / "session1" / "output_strict")


def test_show_dir_invalid_run_name_raises(tmp_path):
    session = tmp_path / "session1"
    session.mkdir()

    with pytest.raises(ValueError, match="forbidden character"):
        show_dir(str(session), run_name="bad/name", output_root_folder=str(tmp_path), input_root_folder=str(tmp_path))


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
        self._select_location_value = ""
        self.widget = types.SimpleNamespace()
        self.store_ids = []
        self.store_id_dropdowns = {}
        self.store_id_textboxes = {}
        self.store_id_control_refs = {}
        self.configure_store_ids_calls = []

    def set_select_location_options(self, options):
        self.select_location_options = options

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
    def __init__(self, folder_path=None):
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
        str(folder),
        inputParameters=_roots_for(folder),
        on_saved=lambda: captured_selector.on_saved_calls.append(None),
    )

    return captured_selector, str(folder)


def test_build_fills_run_name_with_next_free_integer(store_labeling_closures):
    selector, folder_path = store_labeling_closures

    assert selector.get_run_name() == "1"
    assert selector.select_location_options == [str(Path(folder_path) / "output_1")]


# ---------------------------------------------------------------------------
# overwrite_button_actions
# ---------------------------------------------------------------------------


def test_overwrite_button_actions_create_new_file_targets_the_run_name(store_labeling_closures):
    selector, folder_path = store_labeling_closures
    selector._run_name_value = "myrun"

    selector.overwrite_mode_callback(types.SimpleNamespace(new="create_new_file"))

    assert selector.select_location_options == [str(Path(folder_path) / "output_myrun")]


def test_overwrite_button_actions_over_write_file_returns_existing_output_dirs(store_labeling_closures):
    selector, folder_path = store_labeling_closures

    run_folder = Path(folder_path) / "output_1"
    run_folder.mkdir()

    selector.overwrite_mode_callback(types.SimpleNamespace(new="over_write_file"))

    assert selector.select_location_options == [str(run_folder)]


# ---------------------------------------------------------------------------
# run_name_input_changed
# ---------------------------------------------------------------------------


def test_run_name_input_changed_no_op_when_not_create_new_file(store_labeling_closures):
    selector, _ = store_labeling_closures
    selector._overwrite_mode_value = "over_write_file"
    selector.select_location_options = "untouched"
    selector.alert_message = "untouched"

    selector.run_name_callback(types.SimpleNamespace(new="myrun"))

    assert selector.select_location_options == "untouched"
    assert selector.alert_message == "untouched"


def test_run_name_input_changed_updates_select_location_options(store_labeling_closures):
    selector, folder_path = store_labeling_closures
    selector._overwrite_mode_value = "create_new_file"

    selector.run_name_callback(types.SimpleNamespace(new="myrun"))

    expected = str(Path(folder_path) / "output_myrun")
    assert selector.select_location_options == [expected]
    assert selector.alert_message == "#### No alerts !!"


def test_run_name_input_changed_empty_string_falls_back_to_numeric(store_labeling_closures):
    selector, folder_path = store_labeling_closures
    selector._overwrite_mode_value = "create_new_file"

    selector.run_name_callback(types.SimpleNamespace(new=""))

    expected = str(Path(folder_path) / "output_1")
    assert selector.select_location_options == [expected]


def test_run_name_input_changed_invalid_run_name_sets_alert(store_labeling_closures):
    selector, folder_path = store_labeling_closures
    selector._overwrite_mode_value = "create_new_file"

    selector.run_name_callback(types.SimpleNamespace(new="bad/name"))

    assert "Alert" in selector.alert_message
    # When show_dir raises, the run folder resolved when the page was built stands.
    assert selector.select_location_options == [str(Path(folder_path) / "output_1")]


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


def test_save_button_writes_storeslist_and_shows_saved_message(store_labeling_closures, tmp_path):
    selector, _ = store_labeling_closures
    run_folder = str(tmp_path / "my_session_output_1")

    selector._literal_input_2 = {
        "store_ids": ["Dv1A", "Dv2A"],
        "store_labels": ["control_DMS", "signal_DMS"],
    }
    selector._select_location_value = run_folder

    selector.callbacks["save"](None)

    assert selector.alert_message == "#### No alerts !!"
    assert selector.saved_message == f"Saved the store labels to <b>{run_folder}</b>."
    assert selector.on_saved_calls == [None]
    assert (Path(run_folder) / "storesList.csv").exists()


def test_save_button_sets_alert_on_mismatched_lengths(store_labeling_closures, tmp_path):
    selector, _ = store_labeling_closures
    run_folder = str(tmp_path / "my_session_output_1")

    selector._literal_input_2 = {
        "store_ids": ["Dv1A"],
        "store_labels": ["control_DMS", "signal_DMS"],  # length mismatch
    }
    selector._select_location_value = run_folder

    selector.callbacks["save"](None)

    assert "Alert" in selector.alert_message
    assert selector.saved_message is None
    assert selector.on_saved_calls == []


def test_save_button_failed_resave_hides_saved_message(store_labeling_closures, tmp_path):
    selector, _ = store_labeling_closures
    run_folder = str(tmp_path / "my_session_output_1")

    selector._literal_input_2 = {
        "store_ids": ["Dv1A", "Dv2A"],
        "store_labels": ["control_DMS", "signal_DMS"],
    }
    selector._select_location_value = run_folder

    selector.callbacks["save"](None)
    # Saving again in create mode collides with the run folder the first save made.
    selector.callbacks["save"](None)

    assert "Output directory already exists" in selector.alert_message
    assert selector.saved_message is None
    assert selector.on_saved_calls == [None]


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

    selector = build_store_labeling_template(["Dv1A"], [], str(session), inputParameters=_roots_for(session))._widgets[
        "selector"
    ]

    assert selector.run_name.value == "2"
    assert selector.select_location.value == str(session / "output_2")


def test_build_template_overwrite_mode_offers_existing_runs_by_folder_name(panel_extension, tmp_path):
    session = tmp_path / "my_session"
    session.mkdir()
    (session / "my_session_output_1").mkdir()
    (session / "my_session_output_filter_100").mkdir()
    selector = build_store_labeling_template(["Dv1A"], [], str(session), inputParameters=_roots_for(session))._widgets[
        "selector"
    ]

    selector.overwrite_mode.value = "over_write_file"

    assert selector.select_location.options == {
        "my_session_output_1": str(session / "my_session_output_1"),
        "my_session_output_filter_100": str(session / "my_session_output_filter_100"),
    }
    assert selector.select_location.value == str(session / "my_session_output_1")
    assert selector.select_location.visible is True
    assert selector.run_name.visible is False


# ---------------------------------------------------------------------------
# build_store_labeling_template: NPM confirm callback
# ---------------------------------------------------------------------------


def test_build_template_npm_interactive_uses_npm_instructions(panel_extension):
    input_parameters = {"noChannels": 2, **_roots_for(NPM_3_FOLDER)}
    _, _, npm_interactive = read_header(input_parameters, num_ch=2, folder_path=NPM_3_FOLDER)

    template = build_store_labeling_template(
        [], [], NPM_3_FOLDER, inputParameters=input_parameters, npm_interactive=npm_interactive
    )

    instructions = template._widgets["instructions"]
    assert isinstance(instructions, StoreLabelingInstructionsNPM)
    assert instructions.confirm_button is not None


def test_confirm_npm_configuration_writes_params_and_populates_page(panel_extension):
    input_parameters = {"noChannels": 2, **_roots_for(NPM_3_FOLDER)}
    _, _, npm_interactive = read_header(input_parameters, num_ch=2, folder_path=NPM_3_FOLDER)

    template = build_store_labeling_template(
        [], [], NPM_3_FOLDER, inputParameters=input_parameters, npm_interactive=npm_interactive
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
# orchestrate_store_labeling_page
# ---------------------------------------------------------------------------


def test_orchestrate_store_labeling_page_offers_one_page_per_session(panel_extension):
    csv_root = str(Path(str(STUBBED_TESTING_DATA)) / "csv")
    input_parameters = {
        "session_folders": [str(Path(csv_root) / "sample_data_csv_1")],
        "abspath": Path(csv_root),
        "input_root_folder": csv_root,
        "output_root_folder": csv_root,
        "isosbestic_control": True,
        "noChannels": 2,
    }

    with page_links.collect() as pages:
        orchestrate_store_labeling_page(input_parameters)

    (page,) = pages
    assert page.name == "sample_data_csv_1"
    (layout,) = page.content
    assert isinstance(layout, pn.FlexBox)


# ---------------------------------------------------------------------------
# save_store_labels_to_sessions
# ---------------------------------------------------------------------------


class TestSaveStoreLabelsToSessions:
    @pytest.fixture
    def roots(self, isolated_cache):
        """Input and output root folders holding three empty sessions."""
        input_root_folder = isolated_cache / "input_root"
        output_root_folder = isolated_cache / "output_root"
        for session_name in ("sessionA", "sessionB", "sessionC"):
            (input_root_folder / session_name).mkdir(parents=True)
        return input_root_folder, output_root_folder

    @pytest.fixture
    def store_labeling_config(self):
        return {"store_ids": ["Dv1A", "Dv2A"], "store_labels": ["control_DMS", "signal_DMS"]}

    def test_saves_to_every_session_holding_all_the_store_ids(self, roots, store_labeling_config):
        input_root_folder, output_root_folder = roots

        saved_run_folders, skipped_sessions = save_store_labels_to_sessions(
            store_labeling_config=store_labeling_config,
            run_name="1",
            overwrite_mode="create_new_file",
            store_ids_by_session={
                str(input_root_folder / "sessionA"): ["Dv1A", "Dv2A", "PrtN"],
                str(input_root_folder / "sessionB"): ["Dv2A", "Dv1A"],
            },
            output_root_folder=str(output_root_folder),
            input_root_folder=str(input_root_folder),
        )

        assert saved_run_folders == [
            str(output_root_folder / "sessionA" / "output_1"),
            str(output_root_folder / "sessionB" / "output_1"),
        ]
        assert skipped_sessions == {}
        stores_list = (output_root_folder / "sessionB" / "output_1" / "storesList.csv").read_text()
        assert stores_list.splitlines() == ["Dv1A,Dv2A", "control_DMS,signal_DMS"]

    def test_skips_a_session_missing_a_store_id(self, roots, store_labeling_config):
        input_root_folder, output_root_folder = roots
        session_b = str(input_root_folder / "sessionB")

        saved_run_folders, skipped_sessions = save_store_labels_to_sessions(
            store_labeling_config=store_labeling_config,
            run_name="1",
            overwrite_mode="create_new_file",
            store_ids_by_session={session_b: ["Dv1A", "Dv3B"]},
            output_root_folder=str(output_root_folder),
            input_root_folder=str(input_root_folder),
        )

        assert saved_run_folders == []
        assert skipped_sessions == {session_b: "it has no store id(s) ['Dv2A']."}
        assert not (output_root_folder / "sessionB").exists()

    def test_skips_an_npm_session(self, roots, store_labeling_config):
        input_root_folder, output_root_folder = roots
        session_c = str(input_root_folder / "sessionC")

        saved_run_folders, skipped_sessions = save_store_labels_to_sessions(
            store_labeling_config=store_labeling_config,
            run_name="1",
            overwrite_mode="create_new_file",
            store_ids_by_session={session_c: None},
            output_root_folder=str(output_root_folder),
            input_root_folder=str(input_root_folder),
        )

        assert saved_run_folders == []
        assert skipped_sessions == {
            session_c: "its store ids depend on its NPM configuration, so label it on its own page."
        }

    def test_skips_a_session_whose_run_already_exists_when_creating(self, roots, store_labeling_config):
        input_root_folder, output_root_folder = roots
        session_a = str(input_root_folder / "sessionA")
        existing_run_folder = output_root_folder / "sessionA" / "output_1"
        existing_run_folder.mkdir(parents=True)

        saved_run_folders, skipped_sessions = save_store_labels_to_sessions(
            store_labeling_config=store_labeling_config,
            run_name="1",
            overwrite_mode="create_new_file",
            store_ids_by_session={session_a: ["Dv1A", "Dv2A"]},
            output_root_folder=str(output_root_folder),
            input_root_folder=str(input_root_folder),
        )

        assert saved_run_folders == []
        assert skipped_sessions == {
            session_a: (
                f"Output directory already exists: {str(existing_run_folder)!r}. "
                "Choose a different run name or select over_write_file to replace it."
            )
        }

    def test_overwrites_an_existing_run_when_overwriting(self, roots, store_labeling_config):
        input_root_folder, output_root_folder = roots
        existing_run_folder = output_root_folder / "sessionA" / "output_1"
        existing_run_folder.mkdir(parents=True)
        (existing_run_folder / "stale.hdf5").write_text("")

        saved_run_folders, skipped_sessions = save_store_labels_to_sessions(
            store_labeling_config=store_labeling_config,
            run_name="1",
            overwrite_mode="over_write_file",
            store_ids_by_session={str(input_root_folder / "sessionA"): ["Dv1A", "Dv2A"]},
            output_root_folder=str(output_root_folder),
            input_root_folder=str(input_root_folder),
        )

        assert saved_run_folders == [str(existing_run_folder)]
        assert skipped_sessions == {}
        assert sorted(path.name for path in existing_run_folder.iterdir()) == ["completed_steps.json", "storesList.csv"]


class TestSaveToAllSessionsButton:
    @pytest.fixture
    def sessions(self, tmp_path):
        """Three empty sessions under one root: A is labeled, B has A's store ids, C lacks Dv2A."""
        session_paths = {}
        for session_name in ("sessionA", "sessionB", "sessionC"):
            session_paths[session_name] = tmp_path / session_name
            session_paths[session_name].mkdir()
        return session_paths

    @pytest.fixture
    def template(self, panel_extension, sessions):
        template = build_store_labeling_template(
            ["Dv1A", "Dv2A"],
            [],
            str(sessions["sessionA"]),
            inputParameters=_roots_for(sessions["sessionA"]),
            store_ids_by_other_session={
                str(sessions["sessionB"]): ["Dv1A", "Dv2A", "PrtN"],
                str(sessions["sessionC"]): ["Dv1A"],
            },
        )
        template._widgets["selector"].set_literal_input_2(
            {"store_ids": ["Dv1A", "Dv2A"], "store_labels": ["control_DMS", "signal_DMS"]}
        )
        return template

    def test_button_is_shown_when_other_sessions_are_selected(self, template):
        assert template._widgets["selector"].save_to_all_sessions.visible is True

    def test_saves_to_matching_sessions_and_reports_the_rest(self, template, sessions):
        template._hooks["save_to_all_sessions_button"]()

        for session_name in ("sessionA", "sessionB"):
            stores_list = sessions[session_name] / "output_1" / "storesList.csv"
            assert stores_list.read_text().splitlines() == ["Dv1A,Dv2A", "control_DMS,signal_DMS"]
        assert not (sessions["sessionC"] / "output_1").exists()
        assert template._widgets["selector"].alert.object == (
            "#### Alert !! \n Could not save to 1 session(s):\n- sessionC: it has no store id(s) ['Dv2A']."
        )


def test_save_to_all_sessions_button_is_hidden_for_a_single_session(panel_extension, tmp_path):
    session = tmp_path / "sessionA"
    session.mkdir()

    template = build_store_labeling_template(["Dv1A"], [], str(session), inputParameters=_roots_for(session))

    assert template._widgets["selector"].save_to_all_sessions.visible is False
