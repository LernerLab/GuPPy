import json
import pathlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from guppy.utils.utils import (
    GROUP_MEMBERS_FILENAME,
    NPM_PARAM_KEYS,
    GroupMember,
    common_parent_directory,
    discover_group_folders,
    discover_run_folders,
    event_labels_for_analysis,
    get_all_stores_for_combining_data,
    group_folder_for_group,
    group_member_run_folders,
    is_group_folder,
    load_npm_params,
    output_label_under,
    parse_group_name,
    parse_run_name,
    parse_session_basename,
    read_Df,
    read_group_members,
    relative_output_labels,
    resolve_run_folders,
    run_folder_for_run,
    select_run_folders,
    selected_session_runs,
    sibling_run_folders,
    takeOnlyDirs,
    transient_event_labels,
    validate_group_name,
    validate_run_name,
    write_group_members,
    write_npm_params,
)

# ── takeOnlyDirs ──────────────────────────────────────────────────────────────


def test_take_only_dirs_returns_only_directories(tmp_path):
    directory = tmp_path / "a_dir"
    directory.mkdir()
    file = tmp_path / "a_file.txt"
    file.touch()

    result = takeOnlyDirs([str(directory), str(file)])

    assert set(result) == {str(directory)}


def test_take_only_dirs_all_directories_returns_all(tmp_path):
    dir_one = tmp_path / "dir_one"
    dir_two = tmp_path / "dir_two"
    dir_one.mkdir()
    dir_two.mkdir()

    result = takeOnlyDirs([str(dir_one), str(dir_two)])

    assert set(result) == {str(dir_one), str(dir_two)}


def test_take_only_dirs_all_files_returns_empty(tmp_path):
    file_one = tmp_path / "one.txt"
    file_two = tmp_path / "two.txt"
    file_one.touch()
    file_two.touch()

    result = takeOnlyDirs([str(file_one), str(file_two)])

    assert result == []


def test_take_only_dirs_empty_input_returns_empty():
    result = takeOnlyDirs([])

    assert result == []


# ── get_all_stores_for_combining_data ─────────────────────────────────────────


def test_get_all_stores_for_combining_data_single_folder_one_group():
    result = get_all_stores_for_combining_data(["session_output_0"])

    assert len(result) == 1
    assert result[0] == ["session_output_0"]


def test_get_all_stores_for_combining_data_two_indices_two_groups():
    folder_names = ["session_output_0", "session_output_1"]
    result = get_all_stores_for_combining_data(folder_names)

    assert len(result) == 2
    assert ["session_output_0"] in result
    assert ["session_output_1"] in result


def test_get_all_stores_for_combining_data_multiple_folders_same_index_sorted():
    # Both match _output_0; sorted case-insensitively → "Apple_output_0" < "banana_output_0"
    folder_names = ["banana_output_0", "Apple_output_0"]
    result = get_all_stores_for_combining_data(folder_names)

    assert len(result) == 1
    assert result[0] == ["Apple_output_0", "banana_output_0"]


def test_get_all_stores_for_combining_data_no_match_returns_empty():
    result = get_all_stores_for_combining_data(["no_pattern_here", "also_nothing"])

    assert result == []


# ── read_Df ───────────────────────────────────────────────────────────────────


def test_read_df_roundtrip_returns_same_dataframe(tmp_path):
    dataframe = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
    dataframe.to_hdf(tmp_path / "my_event.h5", key="df", mode="w")

    result = read_Df(str(tmp_path), "my_event", name=None)

    pd.testing.assert_frame_equal(result, dataframe)


def test_read_df_with_name_constructs_event_name_filename(tmp_path):
    dataframe = pd.DataFrame({"signal": [4.0, 5.0]})
    dataframe.to_hdf(tmp_path / "lever_press_timestamps.h5", key="df", mode="w")

    result = read_Df(str(tmp_path), "lever_press", name="timestamps")

    pd.testing.assert_frame_equal(result, dataframe)


def test_read_df_without_name_constructs_event_only_filename(tmp_path):
    dataframe = pd.DataFrame({"x": [10.0]})
    dataframe.to_hdf(tmp_path / "event_only.h5", key="df", mode="w")

    result = read_Df(str(tmp_path), "event_only", name=None)

    pd.testing.assert_frame_equal(result, dataframe)


def test_read_df_backslash_in_event_name_is_replaced_with_underscore(tmp_path):
    # Event "a\\b" → filename "a_b.h5"
    dataframe = pd.DataFrame({"y": [7.0, 8.0]})
    dataframe.to_hdf(tmp_path / "a_b.h5", key="df", mode="w")

    result = read_Df(str(tmp_path), "a\\b", name=None)

    pd.testing.assert_frame_equal(result, dataframe)


def test_read_df_forward_slash_in_event_name_is_replaced_with_underscore(tmp_path):
    # Event "a/b" → filename "a_b.h5"
    dataframe = pd.DataFrame({"z": [9.0]})
    dataframe.to_hdf(tmp_path / "a_b.h5", key="df", mode="w")

    result = read_Df(str(tmp_path), "a/b", name=None)

    pd.testing.assert_frame_equal(result, dataframe)


# ── parse_run_name ────────────────────────────────────────────────────────────


def test_parse_run_name_legacy_integer_suffix():
    assert parse_run_name("/sessions/mySession/mySession_output_1") == "1"


def test_parse_run_name_alphanumeric_suffix():
    assert parse_run_name("/sessions/mySession/mySession_output_baseline50") == "baseline50"


def test_parse_run_name_uses_last_marker_occurrence():
    # If a session basename happens to embed "_output_", the last occurrence is the boundary.
    assert parse_run_name("/path/foo_output_data/foo_output_data_output_strict") == "strict"


def test_parse_run_name_trailing_separator_is_tolerated():
    assert parse_run_name("/sessions/mySession/mySession_output_1/") == "1"


def test_parse_run_name_raises_when_marker_missing():
    with pytest.raises(ValueError, match="does not match"):
        parse_run_name("/sessions/no_match_here")


# ── run_folder_for_run ────────────────────────────────────────────────────────


def test_output_dir_for_run_builds_expected_path(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    result = run_folder_for_run(
        str(session), "baseline", output_root_folder=str(tmp_path), input_root_folder=str(tmp_path)
    )
    # Both roots the same, so the session mirrors onto itself and holds its own runs.
    assert result == str(session / "output_baseline")


def test_output_dir_for_run_does_not_create_directory(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    result = run_folder_for_run(str(session), "x", output_root_folder=str(tmp_path), input_root_folder=str(tmp_path))

    assert not Path(result).exists()


def test_output_dir_for_run_mirrors_the_session_under_the_output_root_folder(tmp_path):
    input_root_folder = tmp_path / "data"
    session = input_root_folder / "subject1" / "mySession"
    session.mkdir(parents=True)
    output_base = tmp_path / "derivatives"

    result = run_folder_for_run(
        str(session), "baseline", output_root_folder=str(output_base), input_root_folder=str(input_root_folder)
    )

    assert result == str(output_base / "subject1" / "mySession" / "output_baseline")


def test_output_dir_for_run_keeps_identically_named_sessions_apart(tmp_path):
    input_root_folder = tmp_path / "data"
    first = input_root_folder / "subject1" / "session1"
    second = input_root_folder / "subject2" / "session1"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    output_base = tmp_path / "derivatives"

    assert run_folder_for_run(
        str(first), "1", output_root_folder=str(output_base), input_root_folder=str(input_root_folder)
    ) == str(output_base / "subject1" / "session1" / "output_1")
    assert run_folder_for_run(
        str(second), "1", output_root_folder=str(output_base), input_root_folder=str(input_root_folder)
    ) == str(output_base / "subject2" / "session1" / "output_1")


def test_output_dir_for_run_raises_for_a_session_outside_the_input_root_folder(tmp_path):
    session = tmp_path / "elsewhere" / "mySession"
    session.mkdir(parents=True)
    input_root_folder = tmp_path / "data"
    input_root_folder.mkdir()

    with pytest.raises(ValueError, match="is not inside the input root folder"):
        run_folder_for_run(
            str(session),
            "1",
            output_root_folder=str(tmp_path / "derivatives"),
            input_root_folder=str(input_root_folder),
        )


def test_output_dir_for_run_raises_without_an_input_root_folder(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()

    with pytest.raises(ValueError, match="No input root folder given"):
        run_folder_for_run(str(session), "1", output_root_folder=str(tmp_path / "derivatives"), input_root_folder=None)


# ── discover_run_folders ──────────────────────────────────────────────────────


def test_discover_output_dirs_returns_only_output_dirs(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    (session / "output_1").mkdir()
    (session / "output_2").mkdir()
    (session / "unrelated.txt").touch()
    (session / "raw_data").mkdir()

    result = discover_run_folders(str(session), output_root_folder=str(tmp_path), input_root_folder=str(tmp_path))

    assert result == [
        str(session / "output_1"),
        str(session / "output_2"),
    ]


def test_discover_output_dirs_also_finds_the_pre_beta4_name(tmp_path):
    """An analysis made by an earlier version opens without a mode to switch into."""
    session = tmp_path / "mySession"
    session.mkdir()
    (session / "output_2").mkdir()
    (session / "mySession_output_1").mkdir()

    result = discover_run_folders(str(session), output_root_folder=str(tmp_path), input_root_folder=str(tmp_path))

    assert result == [
        str(session / "mySession_output_1"),
        str(session / "output_2"),
    ]


def test_discover_output_dirs_orders_numeric_then_alpha(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    (session / "output_10").mkdir()
    (session / "output_2").mkdir()
    (session / "output_baseline").mkdir()
    (session / "output_alpha").mkdir()

    result = [
        parse_run_name(directory)
        for directory in discover_run_folders(
            str(session), output_root_folder=str(tmp_path), input_root_folder=str(tmp_path)
        )
    ]

    assert result == ["2", "10", "alpha", "baseline"]


def test_discover_output_dirs_empty_when_no_outputs(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()

    assert discover_run_folders(str(session), output_root_folder=str(tmp_path), input_root_folder=str(tmp_path)) == []


def test_discover_output_dirs_in_base_returns_only_this_sessions_runs(tmp_path):
    input_root_folder = tmp_path / "data"
    session = input_root_folder / "subject1" / "mySession"
    session.mkdir(parents=True)
    output_base = tmp_path / "derivatives"
    mirrored = output_base / "subject1" / "mySession"
    mirrored.mkdir(parents=True)
    (mirrored / "output_1").mkdir()
    (mirrored / "output_baseline").mkdir()
    (output_base / "subject1" / "otherSession").mkdir(parents=True)
    (output_base / "subject1" / "otherSession" / "output_1").mkdir()

    result = discover_run_folders(
        str(session), output_root_folder=str(output_base), input_root_folder=str(input_root_folder)
    )

    assert result == [
        str(mirrored / "output_1"),
        str(mirrored / "output_baseline"),
    ]


def test_discover_output_dirs_empty_when_the_output_root_folder_is_absent(tmp_path):
    input_root_folder = tmp_path / "data"
    session = input_root_folder / "mySession"
    session.mkdir(parents=True)

    assert (
        discover_run_folders(
            str(session), output_root_folder=str(tmp_path / "not_created_yet"), input_root_folder=str(input_root_folder)
        )
        == []
    )


# ── parse_session_basename ────────────────────────────────────────────────────


def test_parse_session_basename_reads_the_mirrored_session_directory():
    assert parse_session_basename("/derivatives/subject1/mySession/output_baseline") == "mySession"


def test_parse_session_basename_reads_the_session_folder_of_an_inside_session_run():
    assert parse_session_basename("/data/mySession/mySession_output_2") == "mySession"


# ── relative_output_labels / output_label_under ───────────────────────────────


class TestRelativeOutputLabels:
    def test_one_directory_is_named_by_its_own_folder(self):
        assert relative_output_labels(["/derivatives/session1/output_1"]) == {
            "/derivatives/session1/output_1": "output_1"
        }

    def test_runs_of_one_session_are_told_apart_by_their_run_names(self):
        paths = ["/derivatives/session1/output_1", "/derivatives/session1/output_baseline"]
        assert relative_output_labels(paths) == {
            "/derivatives/session1/output_1": "output_1",
            "/derivatives/session1/output_baseline": "output_baseline",
        }

    def test_runs_of_different_sessions_carry_the_session(self):
        paths = ["/derivatives/sessionA/output_1", "/derivatives/sessionB/output_1"]
        assert relative_output_labels(paths) == {
            "/derivatives/sessionA/output_1": "sessionA/output_1",
            "/derivatives/sessionB/output_1": "sessionB/output_1",
        }

    def test_sessions_sharing_a_name_carry_their_parents_too(self):
        paths = ["/derivatives/subject1/session1/output_1", "/derivatives/subject2/session1/output_1"]
        assert relative_output_labels(paths) == {
            "/derivatives/subject1/session1/output_1": "subject1/session1/output_1",
            "/derivatives/subject2/session1/output_1": "subject2/session1/output_1",
        }

    def test_every_label_is_the_real_path_below_the_shared_root(self):
        paths = ["/derivatives/subject1/session1/output_1", "/derivatives/subject2/session1/output_1"]
        for path, label in relative_output_labels(paths).items():
            assert path.endswith("/" + label)

    def test_a_group_folder_sits_alongside_run_folders(self):
        paths = ["/derivatives/saline_group", "/derivatives/session1/output_1"]
        assert relative_output_labels(paths) == {
            "/derivatives/saline_group": "saline_group",
            "/derivatives/session1/output_1": "session1/output_1",
        }


class TestOutputLabelUnder:
    def test_names_a_run_folder_by_its_path_below_the_root(self):
        assert (
            output_label_under(path="/derivatives/subject1/session1/output_1", root="/derivatives")
            == "subject1/session1/output_1"
        )

    def test_does_not_depend_on_what_else_is_selected(self):
        # The same run keeps the same label whether or not a same-named session is around.
        assert output_label_under(path="/derivatives/session1/output_1", root="/derivatives") == "session1/output_1"

    def test_the_inside_session_layout_uses_the_folders_own_name(self):
        assert output_label_under(path="/data/session1/session1_output_2", root=None) == "session1_output_2"

    def test_a_directory_outside_the_root_uses_its_own_name(self):
        assert output_label_under(path="/elsewhere/saline_group", root="/derivatives") == "saline_group"


# ── sibling_run_folders ───────────────────────────────────────────────────────


def test_sibling_run_folders_finds_the_sessions_other_runs_in_a_shared_base(tmp_path):
    mirrored = tmp_path / "derivatives" / "subject1" / "mySession"
    mirrored.mkdir(parents=True)
    for name in ("output_1", "output_2"):
        (mirrored / name).mkdir()
    (tmp_path / "derivatives" / "subject1" / "otherSession" / "output_1").mkdir(parents=True)

    result = sibling_run_folders(str(mirrored / "output_1"))

    assert result == [
        str(mirrored / "output_1"),
        str(mirrored / "output_2"),
    ]


def test_sibling_run_folders_finds_runs_inside_the_session_folder(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    (session / "mySession_output_1").mkdir()
    (session / "mySession_output_2").mkdir()

    result = sibling_run_folders(str(session / "mySession_output_2"))

    assert result == [
        str(session / "mySession_output_1"),
        str(session / "mySession_output_2"),
    ]


# ── select_run_folders ────────────────────────────────────────────────────────


def test_select_output_dirs_none_raises(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    (session / "mySession_output_1").mkdir()

    with pytest.raises(ValueError, match="explicit non-empty list"):
        select_run_folders(str(session), inputParameters={"selected_runs": {str(session): None}})


def test_select_output_dirs_filters_to_requested_runs(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    for run_name in ("1", "baseline", "strict"):
        directory = session / f"output_{run_name}"
        directory.mkdir()
        (directory / "storesList.csv").touch()

    result = select_run_folders(
        str(session),
        inputParameters={
            "selected_runs": {str(session): ["baseline"]},
            "input_root_folder": str(tmp_path),
            "output_root_folder": str(tmp_path),
        },
    )

    assert result == [str(session / "output_baseline")]


def test_select_output_dirs_reads_the_output_root_folder(tmp_path):
    input_root_folder = tmp_path / "data"
    session = input_root_folder / "mySession"
    session.mkdir(parents=True)
    mirrored = tmp_path / "derivatives" / "mySession"
    mirrored.mkdir(parents=True)
    for run_name in ("1", "baseline"):
        directory = mirrored / f"output_{run_name}"
        directory.mkdir()
        (directory / "storesList.csv").touch()

    result = select_run_folders(
        str(session),
        inputParameters={
            "selected_runs": {str(session): ["baseline"]},
            "output_root_folder": str(tmp_path / "derivatives"),
            "input_root_folder": str(input_root_folder),
        },
    )

    assert result == [str(mirrored / "output_baseline")]


def test_select_output_dirs_raises_for_missing_run_name(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    (session / "output_1").mkdir()
    (session / "output_1" / "storesList.csv").touch()

    with pytest.raises(ValueError, match="Output directory not found"):
        select_run_folders(
            str(session),
            inputParameters={
                "selected_runs": {str(session): ["nonexistent"]},
                "input_root_folder": str(tmp_path),
                "output_root_folder": str(tmp_path),
            },
        )


def test_select_output_dirs_raises_when_storeslist_missing(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    (session / "output_baseline").mkdir()  # no storesList.csv

    with pytest.raises(ValueError, match="storesList.csv"):
        select_run_folders(
            str(session),
            inputParameters={
                "selected_runs": {str(session): ["baseline"]},
                "input_root_folder": str(tmp_path),
                "output_root_folder": str(tmp_path),
            },
        )


def test_select_output_dirs_empty_list_raises(tmp_path):
    session = tmp_path / "mySession"
    session.mkdir()
    (session / "mySession_output_1").mkdir()

    with pytest.raises(ValueError, match="explicit non-empty list"):
        select_run_folders(str(session), inputParameters={"selected_runs": {str(session): []}})


# ── validate_run_name ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("run_name", ["baseline", "1", "run-2", "v2.0", "alpha_beta"])
def test_validate_run_name_accepts_valid_names(run_name):
    validate_run_name(run_name)  # should not raise


@pytest.mark.parametrize(
    "run_name, match",
    [
        ("", "non-empty"),
        ("   ", "whitespace"),
        (" leading", "whitespace"),
        ("trailing ", "whitespace"),
        ("a/b", "forbidden character"),
        ("a\\b", "forbidden character"),
        ("a:b", "forbidden character"),
        ("a..b", "'..'"),
        ("foo_output_bar", "_output_"),
    ],
)
def test_validate_run_name_rejects_invalid(run_name, match):
    with pytest.raises(ValueError, match=match):
        validate_run_name(run_name)


def test_validate_run_name_rejects_non_string():
    with pytest.raises(ValueError, match="must be a string"):
        validate_run_name(123)


# ── get_all_stores_for_combining_data — new name-based grouping ───────────────


def test_get_all_stores_for_combining_data_groups_by_alphanumeric_run_name():
    folder_names = [
        "/data/sessionA/sessionA_output_baseline",
        "/data/sessionB/sessionB_output_baseline",
        "/data/sessionA/sessionA_output_strict",
    ]

    result = get_all_stores_for_combining_data(folder_names)

    assert result == [
        ["/data/sessionA/sessionA_output_baseline", "/data/sessionB/sessionB_output_baseline"],
        ["/data/sessionA/sessionA_output_strict"],
    ]


def test_get_all_stores_for_combining_data_orders_numeric_before_alpha():
    folder_names = [
        "/d/x/x_output_baseline",
        "/d/y/y_output_2",
        "/d/x/x_output_2",
        "/d/y/y_output_baseline",
    ]

    result = get_all_stores_for_combining_data(folder_names)

    # Numeric "2" group first (sorted by integer value), then alphanumeric "baseline".
    assert result[0] == ["/d/x/x_output_2", "/d/y/y_output_2"]
    assert result[1] == ["/d/x/x_output_baseline", "/d/y/y_output_baseline"]


def test_get_all_stores_for_combining_data_skips_paths_without_marker():
    folder_names = ["/data/no_match", "/data/x/x_output_1"]
    result = get_all_stores_for_combining_data(folder_names)
    assert result == [["/data/x/x_output_1"]]


# ── write_npm_params / load_npm_params ────────────────────────────────────────


def test_write_then_load_npm_params_round_trips(tmp_path):
    run_folder = tmp_path / "session_output_1"
    run_folder.mkdir()
    input_parameters = {
        "npm_split_events": [True, False],
        "npm_time_unit": "milliseconds",
        "npm_timestamp_column_name": "ComputerTimestamp",
        "noChannels": 3,
        "unrelated_key": "ignored",
    }

    write_npm_params(
        run_folder=str(run_folder),
        npm_params={key: input_parameters[key] for key in NPM_PARAM_KEYS},
    )

    assert load_npm_params(str(run_folder)) == {
        "npm_split_events": [True, False],
        "npm_time_unit": "milliseconds",
        "npm_timestamp_column_name": "ComputerTimestamp",
        "noChannels": 3,
    }


def test_load_npm_params_returns_empty_when_file_absent(tmp_path):
    run_folder = tmp_path / "session_output_1"
    run_folder.mkdir()
    assert load_npm_params(str(run_folder)) == {}


def test_load_npm_params_raises_for_file_written_before_the_session_wide_unit(tmp_path):
    # Pre-fix files recorded a per-file unit list whose header-less entries said "seconds"
    # while milliseconds were applied, so the recorded unit cannot be trusted.
    run_folder = tmp_path / "session_output_1"
    run_folder.mkdir()
    (run_folder / ".npm_params.json").write_text(
        json.dumps({"npm_split_events": [True, False], "npm_time_units": ["seconds", "seconds"]})
    )

    with pytest.raises(ValueError, match=r"records no 'npm_time_unit'"):
        load_npm_params(str(run_folder))


class TestTransientEventLabels:
    def test_no_labels_when_toggle_is_off(self):
        parameters = {"useTransientsAsEvents": False, "selectForTransientsComputation": "Both"}
        assert transient_event_labels(inputParameters=parameters) == []

    @pytest.mark.parametrize(
        "select_for_transients, expected",
        [
            ("z_score", ["transients_z_score"]),
            ("dff", ["transients_dff"]),
            ("Both", ["transients_z_score", "transients_dff"]),
        ],
    )
    def test_one_label_per_detected_metric(self, select_for_transients, expected):
        parameters = {"useTransientsAsEvents": True, "selectForTransientsComputation": select_for_transients}
        assert transient_event_labels(inputParameters=parameters) == expected


class TestEventLabelsForAnalysis:
    @pytest.fixture
    def store_array(self):
        return np.array([["Dv1A", "Dv2A", "PrtR"], ["control_DMS", "signal_DMS", "port_entry"]])

    def test_stores_list_labels_only_when_toggle_is_off(self, store_array):
        parameters = {"useTransientsAsEvents": False, "selectForTransientsComputation": "z_score"}
        labels = event_labels_for_analysis(store_array=store_array, inputParameters=parameters)
        assert labels == ["control_DMS", "signal_DMS", "port_entry"]

    def test_transient_labels_appended_when_toggle_is_on(self, store_array):
        parameters = {"useTransientsAsEvents": True, "selectForTransientsComputation": "z_score"}
        labels = event_labels_for_analysis(store_array=store_array, inputParameters=parameters)
        assert labels == ["control_DMS", "signal_DMS", "port_entry", "transients_z_score"]

    def test_duplicate_labels_are_collapsed(self):
        store_array = np.array([["Dv1A", "Dv1B"], ["port_entry", "port_entry"]])
        parameters = {"useTransientsAsEvents": False, "selectForTransientsComputation": "z_score"}
        assert event_labels_for_analysis(store_array=store_array, inputParameters=parameters) == ["port_entry"]


class TestResolveRunFolders:
    @pytest.fixture
    def sessions_with_one_run_each(self, tmp_path):
        """Two sessions, each with a run named "1" mirrored into a shared output base."""
        input_root_folder = tmp_path / "data"
        output_base = tmp_path / "derivatives"
        sessions = []
        for session_name in ("session_a", "session_b"):
            session = input_root_folder / session_name
            session.mkdir(parents=True)
            run_folder = output_base / session_name / "output_1"
            run_folder.mkdir(parents=True)
            (run_folder / "storesList.csv").touch()
            sessions.append(str(session))
        return sessions, str(output_base), str(input_root_folder)

    def test_non_combine_returns_per_session_run_folders(self, sessions_with_one_run_each):
        sessions, output_base, input_root_folder = sessions_with_one_run_each
        result = resolve_run_folders(
            sessions,
            {
                "combine_data": False,
                "output_root_folder": output_base,
                "input_root_folder": input_root_folder,
                "selected_runs": {session: ["1"] for session in sessions},
            },
        )
        assert result == [
            str(Path(output_base) / "session_a" / "output_1"),
            str(Path(output_base) / "session_b" / "output_1"),
        ]

    def test_combine_returns_first_folder_of_each_group(self, sessions_with_one_run_each):
        sessions, output_base, input_root_folder = sessions_with_one_run_each
        result = resolve_run_folders(
            sessions,
            {
                "combine_data": True,
                "output_root_folder": output_base,
                "input_root_folder": input_root_folder,
                "selected_runs": {session: ["1"] for session in sessions},
            },
        )
        # Both runs share the run name "1", so they combine into one group whose first
        # folder (alphabetical by path) represents it.
        assert result == [str(Path(output_base) / "session_a" / "output_1")]


class TestSelectedSessionRuns:
    def test_flattens_sessions_and_runs_in_order(self):
        input_parameters = {"selected_runs": {"/data/A": ["run1", "run2"], "/data/B": ["run1"]}}
        assert selected_session_runs(inputParameters=input_parameters) == [
            ("/data/A", "run1"),
            ("/data/A", "run2"),
            ("/data/B", "run1"),
        ]


class TestParseGroupName:
    def test_returns_name_before_marker(self):
        assert parse_group_name("/data/saline_group") == "saline"

    def test_name_may_contain_underscores(self):
        assert parse_group_name("/data/saline_cohort_2_group") == "saline_cohort_2"

    def test_trailing_separator_is_tolerated(self):
        assert parse_group_name("/data/saline_group/") == "saline"

    def test_raises_when_marker_missing(self):
        with pytest.raises(ValueError, match="does not match"):
            parse_group_name("/data/saline")

    def test_raises_for_bare_marker(self):
        with pytest.raises(ValueError, match="does not match"):
            parse_group_name("/data/_group")


class TestIsGroupFolder:
    def test_true_for_group_folder(self):
        assert is_group_folder("/data/saline_group") is True

    def test_false_for_run_folder(self):
        assert is_group_folder("/data/session_output_1") is False

    def test_false_for_bare_marker(self):
        assert is_group_folder("/data/_group") is False

    def test_false_for_a_run_named_group(self):
        assert is_group_folder("/data/session_output_group") is False


class TestGroupFolderForGroup:
    def test_builds_expected_path(self, tmp_path):
        assert group_folder_for_group(destination_directory=str(tmp_path), group_name="saline") == str(
            tmp_path / "saline_group"
        )

    def test_does_not_create_directory(self, tmp_path):
        group_folder_for_group(destination_directory=str(tmp_path), group_name="saline")
        assert list(tmp_path.iterdir()) == []


class TestDiscoverGroupFolders:
    def test_returns_only_group_folders_sorted_by_name(self, tmp_path):
        for name in ["saline_group", "Cocaine_group", "notes", "session_output_1"]:
            (tmp_path / name).mkdir()
        assert discover_group_folders(str(tmp_path)) == [
            str(tmp_path / "Cocaine_group"),
            str(tmp_path / "saline_group"),
        ]

    def test_empty_when_no_groups(self, tmp_path):
        (tmp_path / "session_output_1").mkdir()
        assert discover_group_folders(str(tmp_path)) == []

    def test_a_run_named_group_is_not_discovered_as_a_group(self, tmp_path):
        # "session_output_group" ends with the group marker but is a run folder.
        session = tmp_path / "session"
        session.mkdir()
        (session / "output_group").mkdir()
        assert discover_group_folders(str(session)) == []
        assert discover_run_folders(
            str(session), output_root_folder=str(tmp_path), input_root_folder=str(tmp_path)
        ) == [str(session / "output_group")]


class TestValidateGroupName:
    @pytest.mark.parametrize("group_name", ["saline", "cohort-2", "v2.0", "alpha_beta", "1"])
    def test_accepts_valid_names(self, group_name):
        validate_group_name(group_name)

    @pytest.mark.parametrize(
        "group_name, match",
        [
            ("", "non-empty"),
            ("   ", "whitespace"),
            (" leading", "whitespace"),
            ("trailing ", "whitespace"),
            ("a/b", "forbidden character"),
            ("a\\b", "forbidden character"),
            ("a:b", "forbidden character"),
            ("a..b", "'..'"),
            ("foo_output_bar", "_output_"),
            ("foo_group", "_group"),
        ],
    )
    def test_rejects_invalid(self, group_name, match):
        with pytest.raises(ValueError, match=match):
            validate_group_name(group_name)

    def test_rejects_non_string(self):
        with pytest.raises(ValueError, match="must be a string"):
            validate_group_name(123)


class TestGroupMembersManifest:
    def test_write_then_read_round_trips(self, tmp_path):
        members = [GroupMember(run_folder="/data/A/A_output_1"), GroupMember(run_folder="/data/B/B_output_2")]
        write_group_members(group_folder=str(tmp_path), members=members)
        assert read_group_members(group_folder=str(tmp_path)) == members

    def test_write_preserves_member_order(self, tmp_path):
        members = [GroupMember(run_folder="/data/Z/Z_output_1"), GroupMember(run_folder="/data/A/A_output_1")]
        write_group_members(group_folder=str(tmp_path), members=members)
        assert read_group_members(group_folder=str(tmp_path)) == members

    def test_manifest_holds_only_the_members_key(self, tmp_path):
        write_group_members(group_folder=str(tmp_path), members=[GroupMember(run_folder="/data/A/A_output_1")])
        with (tmp_path / GROUP_MEMBERS_FILENAME).open() as file:
            assert json.load(file) == {"member_run_folders": ["/data/A/A_output_1"]}

    def test_a_member_covering_some_sites_round_trips(self, tmp_path):
        members = [
            GroupMember(run_folder="/data/pair/output_1", recording_sites={"DMS_A": "DMS"}),
            GroupMember(run_folder="/data/pair/output_1", recording_sites={"DMS_B": "DMS"}),
        ]
        write_group_members(group_folder=str(tmp_path), members=members)

        with (tmp_path / GROUP_MEMBERS_FILENAME).open() as file:
            assert json.load(file) == {
                "member_run_folders": [
                    {"run_folder": "/data/pair/output_1", "recording_sites": {"DMS_A": "DMS"}},
                    {"run_folder": "/data/pair/output_1", "recording_sites": {"DMS_B": "DMS"}},
                ]
            }
        assert read_group_members(group_folder=str(tmp_path)) == members

    def test_read_raises_when_manifest_absent(self, tmp_path):
        with pytest.raises(ValueError, match=GROUP_MEMBERS_FILENAME):
            read_group_members(group_folder=str(tmp_path))


class TestGroupMember:
    def test_a_whole_run_member_covers_every_site_under_its_own_name(self):
        member = GroupMember(run_folder="/out/pair/output_1")
        assert member.group_sites(["DMS_A", "DMS_B"]) == {"DMS_A": "DMS_A", "DMS_B": "DMS_B"}

    def test_a_split_member_covers_and_renames_its_own_sites(self):
        member = GroupMember(run_folder="/out/pair/output_1", recording_sites={"DMS_B": "DMS"})
        assert member.group_sites(["DMS_A", "DMS_B"]) == {"DMS_B": "DMS"}

    def test_label_names_the_covered_sites_of_a_split_member(self):
        member = GroupMember(run_folder="/out/pair/output_1", recording_sites={"DMS_A": "DMS", "NAc_A": "NAc"})
        assert member.label(root="/out") == "pair/output_1 (DMS_A, NAc_A)"

    def test_label_of_a_whole_run_member_is_its_run_label(self):
        assert GroupMember(run_folder="/out/pair/output_1").label(root="/out") == "pair/output_1"

    def test_group_member_run_folders_lists_each_run_once(self):
        members = [
            GroupMember(run_folder="/out/pair/output_1", recording_sites={"DMS_A": "DMS"}),
            GroupMember(run_folder="/out/single/output_1"),
            GroupMember(run_folder="/out/pair/output_1", recording_sites={"DMS_B": "DMS"}),
        ]
        assert group_member_run_folders(members=members) == ["/out/pair/output_1", "/out/single/output_1"]


class TestCommonParentDirectory:
    def test_single_path_returns_its_parent(self):
        paths = [str(pathlib.Path("/data", "sessions", "s1"))]
        assert common_parent_directory(paths=paths) == str(pathlib.Path("/data", "sessions"))

    def test_siblings_return_the_shared_parent(self):
        paths = [
            str(pathlib.Path("/data", "sessions", "s1")),
            str(pathlib.Path("/data", "sessions", "s2")),
        ]
        assert common_parent_directory(paths=paths) == str(pathlib.Path("/data", "sessions"))

    def test_different_parents_return_the_nearest_common_ancestor(self):
        paths = [
            str(pathlib.Path("/data", "tdt_sessions", "s1")),
            str(pathlib.Path("/data", "csv_sessions", "s2")),
        ]
        assert common_parent_directory(paths=paths) == str(pathlib.Path("/data"))

    def test_nesting_depths_return_the_shallowest_ancestor(self):
        paths = [
            str(pathlib.Path("/data", "s1")),
            str(pathlib.Path("/data", "batch_a", "cohort_b", "s2")),
        ]
        assert common_parent_directory(paths=paths) == str(pathlib.Path("/data"))
