from pathlib import Path

import pandas as pd
import pytest

from guppy.utils.session_table import (
    SESSION_TABLE_FILENAME,
    add_sessions,
    group_members_for_run_folders,
    parse_recording_sites,
    read_session_table,
    session_folder,
    session_key,
    session_table_path,
    split_rows,
    update_session_table,
    write_session_table,
)
from guppy.utils.utils import GroupMember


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
            (
                "session,subject,recording_sites\na,mouse1,DMS_A=DMS\na,mouse2,\n",
                "has 2 rows for session 'a', but not every one names its 'recording_sites'",
            ),
            (
                "session,subject,recording_sites\na,mouse1,DMS_A\na,mouse2,DMS_A=DMS\n",
                r"gives recording sites \['DMS_A'\] of session 'a' to more than one row",
            ),
            ("session,recording_sites\na,DMS_A==DMS\n", "unreadable entry 'DMS_A==DMS'"),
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


class TestParseRecordingSites:
    @pytest.mark.parametrize(
        "value, expected",
        [
            ("", None),
            ("  ", None),
            ("DMS_A", {"DMS_A": "DMS_A"}),
            ("DMS_A=DMS", {"DMS_A": "DMS"}),
            (" DMS_A = DMS ; NAc_A=NAc", {"DMS_A": "DMS", "NAc_A": "NAc"}),
        ],
    )
    def test_parses(self, value, expected):
        assert parse_recording_sites(value=value) == expected

    @pytest.mark.parametrize(
        "value, message",
        [
            ("DMS_A;;NAc_A", "unreadable entry ''"),
            ("DMS_A=", "unreadable entry 'DMS_A='"),
            ("=DMS", "unreadable entry '=DMS'"),
            ("DMS_A=DMS; DMS_A=NAc", "lists recording site 'DMS_A' twice"),
            ("DMS_A=DMS; DMS_B=DMS", "gives two recording sites the same name"),
        ],
    )
    def test_rejects(self, value, message):
        with pytest.raises(ValueError, match=message):
            parse_recording_sites(value=value)


def test_a_session_split_into_one_row_per_animal_round_trips(output_root):
    output_root.mkdir()
    table = pd.DataFrame(
        {
            "session": ["pair", "pair", "single"],
            "subject": ["mouse1", "mouse2", "mouse3"],
            "recording_sites": ["DMS_A=DMS", "DMS_B=DMS", ""],
        }
    )

    write_session_table(output_root_folder=str(output_root), table=table)

    pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), table)


def test_split_rows_copies_each_row_below_itself_and_adds_the_recording_sites_column():
    table = pd.DataFrame({"session": ["a", "b", "c"], "subject": ["mouse1", "mouse2", "mouse3"]})

    result = split_rows(table=table, rows=[0, 2])

    expected = pd.DataFrame(
        {
            "session": ["a", "a", "b", "c", "c"],
            "subject": ["mouse1", "mouse1", "mouse2", "mouse3", "mouse3"],
            "recording_sites": ["", "", "", "", ""],
        }
    )
    pd.testing.assert_frame_equal(result, expected)


class TestGroupMembersForRunFolders:
    def test_every_run_is_one_member_without_a_session_table(self, output_root):
        run_folder = str(output_root / "pair" / "output_1")

        members = group_members_for_run_folders(run_folders=[run_folder], output_root_folder=str(output_root))

        assert members == [GroupMember(run_folder=run_folder)]

    def test_a_run_of_a_split_session_is_one_member_per_row(self, output_root):
        output_root.mkdir()
        (output_root / SESSION_TABLE_FILENAME).write_text(
            "session,subject,recording_sites\n"
            "shared/pair,mouse1,DMS_A=DMS; NAc_A=NAc\n"
            "shared/pair,mouse2,DMS_B=DMS\n"
            "single,mouse3,\n"
        )
        pair_run = str(output_root / "shared" / "pair" / "output_1")
        single_run = str(output_root / "single" / "output_1")

        members = group_members_for_run_folders(run_folders=[single_run, pair_run], output_root_folder=str(output_root))

        assert members == [
            GroupMember(run_folder=single_run),
            GroupMember(run_folder=pair_run, recording_sites={"DMS_A": "DMS", "NAc_A": "NAc"}),
            GroupMember(run_folder=pair_run, recording_sites={"DMS_B": "DMS"}),
        ]
