import pandas as pd
import panel as pn
import pytest

from guppy.frontend.group_labeling import GroupLabelingPage
from guppy.frontend.input_parameters import NO_COMPARISON_LABEL
from guppy.utils.session_table import SESSION_TABLE_FILENAME, read_session_table


@pytest.fixture
def input_root(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def session_folders(input_root):
    return [str(input_root / "mouse1" / "day1"), str(input_root / "mouse1" / "day2"), str(input_root / "mouse2_day1")]


@pytest.fixture
def output_root(tmp_path):
    return tmp_path / "analysis"


@pytest.fixture
def compare_by(panel_extension):
    return pn.widgets.Select(name="Compare By", options={NO_COMPARISON_LABEL: ""}, value="")


@pytest.fixture
def page(input_root, output_root, session_folders, compare_by):
    return GroupLabelingPage(
        input_root_folder=str(input_root),
        output_root_folder=str(output_root),
        session_folders=session_folders,
        compare_by=compare_by,
    )


SESSIONS = ["mouse1/day1", "mouse1/day2", "mouse2_day1"]


def grid_table(**columns: list[str]) -> dict:
    """The grid's contents with the three sessions and the given columns, as the browser sends them."""
    headers = ["session", *columns]
    rows = [[session, *(values[i] for values in columns.values())] for i, session in enumerate(SESSIONS)]
    return {"headers": headers, "rows": rows}


class TestGroupLabelingPage:
    def test_opening_creates_the_table_on_disk(self, page, output_root):
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\nmouse1/day1\nmouse1/day2\nmouse2_day1\n"
        assert list(page.table["session"]) == SESSIONS

    def test_grid_shows_the_table_with_the_session_column_read_only(self, page):
        assert page.spreadsheet.table == {
            "headers": ["session"],
            "rows": [["mouse1/day1"], ["mouse1/day2"], ["mouse2_day1"]],
        }
        assert page.spreadsheet.read_only_columns == 1

    def test_column_added_in_the_grid_is_saved(self, page, output_root):
        page.spreadsheet.table = grid_table(subject=["", "", ""])

        assert (output_root / SESSION_TABLE_FILENAME).read_text() == (
            "session,subject\nmouse1/day1,\nmouse1/day2,\nmouse2_day1,\n"
        )

    def test_column_renamed_in_the_grid_is_saved(self, page, output_root):
        page.spreadsheet.table = grid_table(subject=["mouse1", "mouse1", "mouse2"])

        page.spreadsheet.table = grid_table(animal=["mouse1", "mouse1", "mouse2"])

        assert (output_root / SESSION_TABLE_FILENAME).read_text() == (
            "session,animal\nmouse1/day1,mouse1\nmouse1/day2,mouse1\nmouse2_day1,mouse2\n"
        )

    def test_column_deleted_in_the_grid_is_saved(self, page, output_root):
        page.spreadsheet.table = grid_table(subject=["", "", ""], sex=["", "", ""])

        page.spreadsheet.table = grid_table(sex=["", "", ""])

        assert (
            output_root / SESSION_TABLE_FILENAME
        ).read_text() == "session,sex\nmouse1/day1,\nmouse1/day2,\nmouse2_day1,\n"

    def test_cell_edit_in_the_grid_is_saved(self, page, output_root):
        page.spreadsheet.table = grid_table(sex=["", "", "F"])

        expected = pd.DataFrame({"session": SESSIONS, "sex": ["", "", "F"]})
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)

    def test_row_deleted_in_the_grid_is_saved(self, page, output_root):
        page.spreadsheet.table = {
            "headers": ["session", "subject"],
            "rows": [["mouse1/day1", "mouse1"], ["mouse2_day1", "mouse2"]],
        }

        expected = pd.DataFrame({"session": ["mouse1/day1", "mouse2_day1"], "subject": ["mouse1", "mouse2"]})
        pd.testing.assert_frame_equal(page.table, expected)
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)

    def test_reopening_keeps_saved_columns_and_adds_newly_selected_sessions(
        self, page, input_root, output_root, compare_by
    ):
        page.spreadsheet.table = grid_table(subject=["", "", ""])

        reopened = GroupLabelingPage(
            input_root_folder=str(input_root),
            output_root_folder=str(output_root),
            session_folders=[str(input_root / "mouse3_day1")],
            compare_by=compare_by,
        )

        expected = pd.DataFrame({"session": [*SESSIONS, "mouse3_day1"], "subject": ["", "", "", ""]})
        pd.testing.assert_frame_equal(reopened.table, expected)


class TestGroupsSection:
    @pytest.fixture
    def page_with_treatment(self, page):
        page.spreadsheet.table = grid_table(treatment=["saline", "drug", ""])
        return page

    def test_offers_each_added_column_to_compare_by(self, page, compare_by):
        page.spreadsheet.table = grid_table(subject=["", "", ""], treatment=["", "", ""])

        assert compare_by.options == {"None": "", "subject": "subject", "treatment": "treatment"}

    def test_prompts_for_a_column_until_one_is_chosen(self, page):
        assert page.groups_preview.object == "Choose a column to see the groups it makes."

    def test_previews_the_groups_of_the_chosen_column(self, page_with_treatment, compare_by):
        compare_by.value = "treatment"

        assert page_with_treatment.groups_preview.object == (
            "2 group(s) from the 3 selected session(s):\n"
            "\n"
            "- drug: 1 session(s)\n"
            "- saline: 1 session(s)\n"
            "\n"
            "These selected sessions have no 'treatment' value, so Group Analysis will stop until they get one "
            "or are deselected: mouse2_day1"
        )

    def test_filling_a_cell_updates_the_preview(self, page_with_treatment, compare_by):
        compare_by.value = "treatment"

        page_with_treatment.spreadsheet.table = grid_table(treatment=["saline", "drug", "saline"])

        assert page_with_treatment.groups_preview.object == (
            "2 group(s) from the 3 selected session(s):\n\n- drug: 1 session(s)\n- saline: 2 session(s)"
        )

    def test_deleting_the_chosen_column_clears_the_choice(self, page_with_treatment, compare_by):
        compare_by.value = "treatment"

        page_with_treatment.spreadsheet.table = grid_table()

        assert compare_by.options == {"None": ""}
        assert compare_by.value == ""
        assert page_with_treatment.groups_preview.object == "Choose a column to see the groups it makes."
