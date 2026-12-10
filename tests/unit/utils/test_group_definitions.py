from pathlib import Path

import pandas as pd
import pytest

from guppy.utils.group_definitions import (
    compare_by_columns,
    compare_by_folder,
    compared_group_folders,
    define_groups,
    member_attributes,
    session_values,
)
from guppy.utils.session_table import write_session_table

SESSIONS = ["mouse1/day1", "mouse1/day2", "mouse2/day1"]


@pytest.fixture
def project(tmp_path):
    """An input root with three sessions, each holding one labeled run ``1``, and a session table."""
    input_root_folder = tmp_path / "input"
    output_root_folder = tmp_path / "output"
    for session in SESSIONS:
        (input_root_folder / session).mkdir(parents=True)
        run_folder = output_root_folder / session / "output_1"
        run_folder.mkdir(parents=True)
        (run_folder / "storesList.csv").touch()
    write_session_table(
        output_root_folder=str(output_root_folder),
        table=pd.DataFrame(
            {
                "session": SESSIONS,
                "subject": ["mouse1", "mouse1", "mouse2"],
                "sex": ["F", "F", "M"],
                "drug": ["saline", "cocaine", "saline"],
            }
        ),
    )
    return input_root_folder, output_root_folder


@pytest.fixture
def input_parameters(project):
    input_root_folder, output_root_folder = project
    session_folders = [str(input_root_folder / session) for session in SESSIONS]
    return {
        "compare_by": ["drug"],
        "average_within": [],
        "session_folders": session_folders,
        "selected_runs": {session_folder: ["1"] for session_folder in session_folders},
        "input_root_folder": str(input_root_folder),
        "output_root_folder": str(output_root_folder),
    }


class TestCompareByColumns:
    def test_lists_user_columns(self, project):
        _, output_root_folder = project
        assert compare_by_columns(output_root_folder=str(output_root_folder)) == ["run name", "subject", "sex", "drug"]

    def test_no_table(self, tmp_path):
        assert compare_by_columns(output_root_folder=str(tmp_path)) == ["run name"]


class TestSessionValues:
    def test_reads_column(self, project):
        input_root_folder, output_root_folder = project
        session_folders = [str(input_root_folder / "mouse2/day1"), str(input_root_folder / "mouse3/day1")]
        values = session_values(
            session_folders=session_folders,
            compare_by="sex",
            input_root_folder=str(input_root_folder),
            output_root_folder=str(output_root_folder),
        )
        assert values == {session_folders[0]: "M", session_folders[1]: None}

    def test_unknown_column(self, project):
        input_root_folder, output_root_folder = project
        with pytest.raises(ValueError, match="'age' is not a column of the session table"):
            session_values(
                session_folders=[],
                compare_by="age",
                input_root_folder=str(input_root_folder),
                output_root_folder=str(output_root_folder),
            )


class TestDefineGroups:
    def test_splits_sessions_by_value(self, input_parameters, tmp_path):
        groups = define_groups(inputParameters=input_parameters)
        output = tmp_path / "output"
        assert groups == {
            str(output / "groups/drug/cocaine_group"): [str(output / "mouse1/day2/output_1")],
            str(output / "groups/drug/saline_group"): [
                str(output / "mouse1/day1/output_1"),
                str(output / "mouse2/day1/output_1"),
            ],
        }

    def test_groups_only_selected_sessions(self, input_parameters, tmp_path):
        input_parameters["compare_by"] = ["sex"]
        input_parameters["session_folders"] = input_parameters["session_folders"][1:]
        groups = define_groups(inputParameters=input_parameters)
        output = tmp_path / "output"
        assert groups == {
            str(output / "groups/sex/F_group"): [str(output / "mouse1/day2/output_1")],
            str(output / "groups/sex/M_group"): [str(output / "mouse2/day1/output_1")],
        }

    def test_session_missing_from_table(self, input_parameters, tmp_path):
        unlisted = tmp_path / "input" / "mouse3" / "day1"
        unlisted.mkdir(parents=True)
        input_parameters["session_folders"].append(str(unlisted))
        with pytest.raises(ValueError, match="have no row in the session table"):
            define_groups(inputParameters=input_parameters)

    def test_session_without_value(self, input_parameters, project):
        _, output_root_folder = project
        write_session_table(
            output_root_folder=str(output_root_folder),
            table=pd.DataFrame({"session": SESSIONS, "drug": ["saline", "", "saline"]}),
        )
        with pytest.raises(ValueError, match="have no value in the session table's 'drug' column"):
            define_groups(inputParameters=input_parameters)

    def test_value_that_cannot_name_a_folder(self, input_parameters, project):
        _, output_root_folder = project
        write_session_table(
            output_root_folder=str(output_root_folder),
            table=pd.DataFrame({"session": SESSIONS, "drug": ["saline", "a/b", "saline"]}),
        )
        with pytest.raises(ValueError, match="'drug' value 'a/b' cannot name a group folder"):
            define_groups(inputParameters=input_parameters)

    def test_session_with_two_runs(self, input_parameters, tmp_path):
        second_run = tmp_path / "output" / "mouse1/day1" / "output_2"
        second_run.mkdir()
        (second_run / "storesList.csv").touch()
        input_parameters["selected_runs"][input_parameters["session_folders"][0]] = ["1", "2"]
        with pytest.raises(
            ValueError, match="has 2 selected runs, but a group made by a session-table column takes one run"
        ):
            define_groups(inputParameters=input_parameters)

    def test_each_column_makes_its_own_groups(self, input_parameters, tmp_path):
        input_parameters["compare_by"] = ["sex", "drug"]
        groups = define_groups(inputParameters=input_parameters)
        output = tmp_path / "output"
        assert groups == {
            str(output / "groups/sex/F_group"): [
                str(output / "mouse1/day1/output_1"),
                str(output / "mouse1/day2/output_1"),
            ],
            str(output / "groups/sex/M_group"): [str(output / "mouse2/day1/output_1")],
            str(output / "groups/drug/cocaine_group"): [str(output / "mouse1/day2/output_1")],
            str(output / "groups/drug/saline_group"): [
                str(output / "mouse1/day1/output_1"),
                str(output / "mouse2/day1/output_1"),
            ],
        }


class TestMemberAttributes:
    def test_reads_each_runs_values(self, input_parameters, tmp_path):
        input_parameters["average_within"] = ["subject", "sex"]
        output = tmp_path / "output"
        assert member_attributes(inputParameters=input_parameters) == {
            str(output / "mouse1/day1/output_1"): {"subject": "mouse1", "sex": "F"},
            str(output / "mouse1/day2/output_1"): {"subject": "mouse1", "sex": "F"},
            str(output / "mouse2/day1/output_1"): {"subject": "mouse2", "sex": "M"},
        }

    def test_no_column(self, input_parameters, tmp_path):
        output = tmp_path / "output"
        assert member_attributes(inputParameters=input_parameters) == {
            str(output / "mouse1/day1/output_1"): {},
            str(output / "mouse1/day2/output_1"): {},
            str(output / "mouse2/day1/output_1"): {},
        }

    def test_column_also_compared_by(self, input_parameters):
        input_parameters["average_within"] = ["subject", "drug"]
        with pytest.raises(ValueError, match=r"\['drug'\] are chosen both to compare by and to average within"):
            member_attributes(inputParameters=input_parameters)

    def test_session_without_value(self, input_parameters, project):
        _, output_root_folder = project
        write_session_table(
            output_root_folder=str(output_root_folder),
            table=pd.DataFrame({"session": SESSIONS, "subject": ["mouse1", "", "mouse2"], "drug": ["saline"] * 3}),
        )
        input_parameters["average_within"] = ["subject"]
        with pytest.raises(ValueError, match="have no value in the session table's 'subject' column"):
            member_attributes(inputParameters=input_parameters)


class TestDefineGroupsByRunName:
    @pytest.fixture
    def two_runs_each(self, input_parameters, tmp_path):
        """Every session also holds a run ``2``; the first session has only run ``1`` selected."""
        for session in SESSIONS:
            run_folder = tmp_path / "output" / session / "output_2"
            run_folder.mkdir()
            (run_folder / "storesList.csv").touch()
        session_folders = input_parameters["session_folders"]
        input_parameters["compare_by"] = ["run name"]
        input_parameters["selected_runs"] = {
            session_folders[0]: ["1"],
            session_folders[1]: ["1", "2"],
            session_folders[2]: ["2", "1"],
        }
        return input_parameters

    def test_makes_one_group_per_run_name(self, two_runs_each, tmp_path):
        groups = define_groups(inputParameters=two_runs_each)
        output = tmp_path / "output"
        assert groups == {
            str(output / "groups/run name/1_group"): [
                str(output / "mouse1/day1/output_1"),
                str(output / "mouse1/day2/output_1"),
                str(output / "mouse2/day1/output_1"),
            ],
            str(output / "groups/run name/2_group"): [
                str(output / "mouse1/day2/output_2"),
                str(output / "mouse2/day1/output_2"),
            ],
        }

    def test_needs_no_session_table(self, two_runs_each, tmp_path):
        (tmp_path / "output" / "guppy_session_table.csv").unlink()
        groups = define_groups(inputParameters=two_runs_each)
        assert list(groups) == [
            str(tmp_path / "output/groups/run name/1_group"),
            str(tmp_path / "output/groups/run name/2_group"),
        ]


class TestComparedGroupFolders:
    def test_no_column(self, tmp_path):
        assert compared_group_folders(compare_by=[], output_root_folder=str(tmp_path)) == []

    def test_not_analyzed_yet(self, tmp_path):
        assert compared_group_folders(compare_by=["sex"], output_root_folder=str(tmp_path)) == []

    def test_lists_written_groups(self, tmp_path):
        destination = Path(compare_by_folder(output_root_folder=str(tmp_path), compare_by="sex"))
        (destination / "M_group").mkdir(parents=True)
        (destination / "F_group").mkdir()
        assert compared_group_folders(compare_by=["sex"], output_root_folder=str(tmp_path)) == [
            str(destination / "F_group"),
            str(destination / "M_group"),
        ]

    def test_lists_each_columns_groups_in_order(self, tmp_path):
        sex = Path(compare_by_folder(output_root_folder=str(tmp_path), compare_by="sex"))
        drug = Path(compare_by_folder(output_root_folder=str(tmp_path), compare_by="drug"))
        (sex / "M_group").mkdir(parents=True)
        (drug / "saline_group").mkdir(parents=True)
        (drug / "cocaine_group").mkdir()
        assert compared_group_folders(compare_by=["sex", "drug", "subject"], output_root_folder=str(tmp_path)) == [
            str(sex / "M_group"),
            str(drug / "cocaine_group"),
            str(drug / "saline_group"),
        ]
