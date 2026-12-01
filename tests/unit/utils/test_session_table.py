from pathlib import Path

import pandas as pd
import pytest

from guppy.utils.session_table import (
    SESSION_TABLE_FILENAME,
    add_sessions,
    discover_sessions,
    read_session_table,
    session_folder,
    session_key,
    session_table_path,
    update_session_table,
    write_session_table,
)


def make_session(folder: Path) -> Path:
    """Make a session folder that format detection recognizes from its file names alone."""
    folder.mkdir(parents=True)
    (folder / "recording.ppd").write_bytes(b"")
    return folder


@pytest.fixture
def input_root(tmp_path):
    """A lab-shaped input tree: nested subjects, a flat session, and a folder shared by two subjects.

    ``subject1`` also keeps a notes CSV beside its sessions, in a layout format detection rejects,
    so reading it would raise.
    """
    root = tmp_path / "data"
    make_session(root / "subject1" / "day1")
    make_session(root / "subject1" / "day2")
    (root / "subject1" / "notes.csv").write_text("weight,age,cage\n25,10,A\n")
    make_session(root / "subject2_day1")
    make_session(root / "shared" / "subject3_day1")
    make_session(root / "shared" / "subject4_day1")
    (root / "empty_folder").mkdir()
    return root


@pytest.fixture
def output_root(tmp_path):
    return tmp_path / "analysis"


EXPECTED_SESSIONS = [
    "shared/subject3_day1",
    "shared/subject4_day1",
    "subject1/day1",
    "subject1/day2",
    "subject2_day1",
]


class TestDiscoverSessions:
    def test_finds_nested_flat_and_shared_sessions(self, input_root, output_root):
        sessions = discover_sessions(input_root_folder=str(input_root), output_root_folder=str(output_root))

        assert sessions == [str(input_root.resolve() / session) for session in EXPECTED_SESSIONS]

    def test_skips_run_folders_inside_a_session(self, input_root, output_root):
        run_folder = input_root / "subject2_day1" / "subject2_day1_output_1"
        make_session(run_folder)

        sessions = discover_sessions(input_root_folder=str(input_root), output_root_folder=str(input_root))

        assert sessions == [str(input_root.resolve() / session) for session in EXPECTED_SESSIONS]

    def test_skips_an_output_root_nested_in_the_input_root(self, input_root):
        nested_output_root = input_root / "analysis"
        make_session(nested_output_root / "copied_session")

        sessions = discover_sessions(input_root_folder=str(input_root), output_root_folder=str(nested_output_root))

        assert sessions == [str(input_root.resolve() / session) for session in EXPECTED_SESSIONS]

    def test_skips_hidden_and_group_folders(self, input_root, output_root):
        make_session(input_root / ".cache" / "session")
        make_session(input_root / "saline_group")

        sessions = discover_sessions(input_root_folder=str(input_root), output_root_folder=str(output_root))

        assert sessions == [str(input_root.resolve() / session) for session in EXPECTED_SESSIONS]

    def test_never_returns_the_input_root_itself(self, tmp_path, output_root):
        root = make_session(tmp_path / "single_session")

        assert discover_sessions(input_root_folder=str(root), output_root_folder=str(output_root)) == []


class TestSessionKey:
    def test_names_a_session_by_its_path_below_the_input_root(self, input_root):
        key = session_key(session_path=str(input_root / "subject1" / "day1"), input_root_folder=str(input_root))

        assert key == "subject1/day1"

    def test_round_trips_through_session_folder(self, input_root):
        folder = session_folder(session="subject1/day1", input_root_folder=str(input_root))

        assert folder == str(input_root / "subject1" / "day1")

    def test_rejects_a_folder_outside_the_input_root(self, tmp_path, input_root):
        with pytest.raises(ValueError, match="is not inside the input root folder"):
            session_key(session_path=str(tmp_path / "elsewhere"), input_root_folder=str(input_root))


class TestUpdateSessionTable:
    def test_creates_the_table_with_a_row_per_session(self, input_root, output_root):
        table = update_session_table(input_root_folder=str(input_root), output_root_folder=str(output_root))

        assert list(table.columns) == ["session"]
        assert list(table["session"]) == EXPECTED_SESSIONS
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == (
            "session\n"
            "shared/subject3_day1\n"
            "shared/subject4_day1\n"
            "subject1/day1\n"
            "subject1/day2\n"
            "subject2_day1\n"
        )

    def test_appends_new_sessions_and_keeps_existing_rows_and_values(self, input_root, output_root):
        output_root.mkdir()
        (output_root / SESSION_TABLE_FILENAME).write_text(
            "session,subject,sex\n" "subject2_day1,mouse2,F\n" "subject1/day1,mouse1,M\n" "retired/session,mouse9,F\n"
        )

        table = update_session_table(input_root_folder=str(input_root), output_root_folder=str(output_root))

        expected = pd.DataFrame(
            {
                "session": [
                    "subject2_day1",
                    "subject1/day1",
                    "retired/session",
                    "shared/subject3_day1",
                    "shared/subject4_day1",
                    "subject1/day2",
                ],
                "subject": ["mouse2", "mouse1", "mouse9", "", "", ""],
                "sex": ["F", "M", "F", "", "", ""],
            }
        )
        pd.testing.assert_frame_equal(table, expected)
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)


class TestReadSessionTable:
    def test_keeps_every_cell_as_written(self, output_root):
        output_root.mkdir()
        (output_root / SESSION_TABLE_FILENAME).write_text("dose,session\nNA,a\n007,b\n,c\n")

        table = read_session_table(output_root_folder=str(output_root))

        expected = pd.DataFrame({"session": ["a", "b", "c"], "dose": ["NA", "007", ""]})
        pd.testing.assert_frame_equal(table, expected)

    def test_missing_table_raises_file_not_found(self, output_root):
        with pytest.raises(FileNotFoundError):
            read_session_table(output_root_folder=str(output_root))

    @pytest.mark.parametrize(
        "contents, message",
        [
            ("subject\nmouse1\n", "has no 'session' column"),
            ("session,subject\na,mouse1\na,mouse2\n", r"lists these sessions more than once: \['a'\]"),
            ("session,subject\n,mouse1\n", "has a row with an empty 'session' value"),
        ],
    )
    def test_rejects_an_invalid_table(self, output_root, contents, message):
        output_root.mkdir()
        (output_root / SESSION_TABLE_FILENAME).write_text(contents)

        with pytest.raises(ValueError, match=message):
            read_session_table(output_root_folder=str(output_root))


class TestWriteSessionTable:
    def test_writes_session_first_and_missing_values_as_empty_cells(self, output_root):
        output_root.mkdir()
        table = pd.DataFrame({"subject": ["mouse1", None], "session": ["a", "b"]})

        write_session_table(output_root_folder=str(output_root), table=table)

        assert Path(session_table_path(output_root_folder=str(output_root))).read_text() == (
            "session,subject\na,mouse1\nb,\n"
        )

    def test_refuses_a_duplicated_session_and_leaves_the_file_alone(self, output_root):
        output_root.mkdir()
        (output_root / SESSION_TABLE_FILENAME).write_text("session\na\n")
        table = pd.DataFrame({"session": ["a", "a"]})

        with pytest.raises(ValueError, match="more than once"):
            write_session_table(output_root_folder=str(output_root), table=table)
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\na\n"


def test_add_sessions_appends_only_unlisted_sessions_sorted():
    table = pd.DataFrame({"session": ["b"], "subject": ["mouse1"]})

    result = add_sessions(table=table, sessions=["c", "b", "a"])

    expected = pd.DataFrame({"session": ["b", "a", "c"], "subject": ["mouse1", "", ""]})
    pd.testing.assert_frame_equal(result, expected)
