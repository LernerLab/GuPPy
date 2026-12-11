from pathlib import Path

import pandas as pd
import pytest

from guppy.utils.session_table import (
    SESSION_TABLE_FILENAME,
    add_sessions,
    read_session_table,
    session_folder,
    session_key,
    session_table_path,
    update_session_table,
    write_session_table,
)


@pytest.fixture
def input_root(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def output_root(tmp_path):
    return tmp_path / "analysis"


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
    def test_creates_the_table_with_a_row_per_given_session(self, input_root, output_root):
        session_folders = [str(input_root / "subject2_day1"), str(input_root / "subject1" / "day1")]

        table = update_session_table(
            input_root_folder=str(input_root), output_root_folder=str(output_root), session_folders=session_folders
        )

        assert list(table.columns) == ["session"]
        assert list(table["session"]) == ["subject1/day1", "subject2_day1"]
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\nsubject1/day1\nsubject2_day1\n"

    def test_appends_new_sessions_and_keeps_rows_left_out_of_the_selection(self, input_root, output_root):
        output_root.mkdir()
        (output_root / SESSION_TABLE_FILENAME).write_text(
            "session,subject,sex\n" "subject2_day1,mouse2,F\n" "subject1/day1,mouse1,M\n" "retired/session,mouse9,F\n"
        )
        session_folders = [
            str(input_root / "subject1" / "day2"),
            str(input_root / "subject1" / "day1"),
            str(input_root / "shared" / "subject3_day1"),
        ]

        table = update_session_table(
            input_root_folder=str(input_root), output_root_folder=str(output_root), session_folders=session_folders
        )

        expected = pd.DataFrame(
            {
                "session": [
                    "subject2_day1",
                    "subject1/day1",
                    "retired/session",
                    "shared/subject3_day1",
                    "subject1/day2",
                ],
                "subject": ["mouse2", "mouse1", "mouse9", "", ""],
                "sex": ["F", "M", "F", "", ""],
            }
        )
        pd.testing.assert_frame_equal(table, expected)
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)

    def test_no_sessions_creates_an_empty_table(self, input_root, output_root):
        table = update_session_table(
            input_root_folder=str(input_root), output_root_folder=str(output_root), session_folders=[]
        )

        assert list(table.columns) == ["session"]
        assert len(table) == 0
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\n"

    def test_a_session_outside_the_input_root_writes_nothing(self, tmp_path, input_root, output_root):
        with pytest.raises(ValueError, match="is not inside the input root folder"):
            update_session_table(
                input_root_folder=str(input_root),
                output_root_folder=str(output_root),
                session_folders=[str(tmp_path / "elsewhere")],
            )
        assert not (output_root / SESSION_TABLE_FILENAME).exists()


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

    @pytest.mark.parametrize("reserved", ["run name", "recording sites"])
    def test_refuses_a_column_guppy_fills_in(self, output_root, reserved):
        output_root.mkdir()
        table = pd.DataFrame({"session": ["a"], reserved: ["1"]})

        with pytest.raises(ValueError, match=f"has a '{reserved}' column, a name GuPPy keeps for a column it fills in"):
            write_session_table(output_root_folder=str(output_root), table=table)


def test_add_sessions_appends_only_unlisted_sessions_sorted():
    table = pd.DataFrame({"session": ["b"], "subject": ["mouse1"]})

    result = add_sessions(table=table, sessions=["c", "b", "a"])

    expected = pd.DataFrame({"session": ["b", "a", "c"], "subject": ["mouse1", "", ""]})
    pd.testing.assert_frame_equal(result, expected)
