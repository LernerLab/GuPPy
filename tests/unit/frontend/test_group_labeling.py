import pandas as pd
import panel as pn
import pytest
from panel.models.tabulator import CellClickEvent, TableEditEvent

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


class TestGroupLabelingPage:
    def test_opening_creates_the_table_on_disk(self, page, output_root):
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\nmouse1/day1\nmouse1/day2\nmouse2_day1\n"
        assert list(page.table["session"]) == ["mouse1/day1", "mouse1/day2", "mouse2_day1"]

    def test_session_column_is_not_editable(self, page):
        assert page.table_widget.editors == {"session": None}

    def test_add_column_saves_it_and_offers_it_for_removing(self, page, output_root):
        page.new_column_name.value = " subject "

        page.add_column_from_widgets()

        assert (output_root / SESSION_TABLE_FILENAME).read_text() == (
            "session,subject\nmouse1/day1,\nmouse1/day2,\nmouse2_day1,\n"
        )
        assert page.remove_column_select.options == ["subject"]
        assert page.new_column_name.value == ""

    @pytest.mark.parametrize("name, message", [("", "Type a name"), ("session", "already has a column")])
    def test_add_column_rejects_blank_and_existing_names(self, page, name, message):
        with pytest.raises(ValueError, match=message):
            page.add_column(name=name)

    def test_remove_column_saves_the_table_without_it(self, page, output_root):
        page.add_column(name="subject")
        page.add_column(name="sex")
        page.remove_column_select.value = "subject"

        page.remove_column_from_widgets()

        assert (
            output_root / SESSION_TABLE_FILENAME
        ).read_text() == "session,sex\nmouse1/day1,\nmouse1/day2,\nmouse2_day1,\n"
        assert page.remove_column_select.options == ["sex"]

    def test_cell_edit_is_saved(self, page, output_root):
        page.add_column(name="sex")
        page.table_widget.patch({"sex": [(2, "F")]})

        page.on_cell_edited(TableEditEvent(model=None, column="sex", row=2, value="F", old=""))

        expected = pd.DataFrame({"session": ["mouse1/day1", "mouse1/day2", "mouse2_day1"], "sex": ["", "", "F"]})
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)

    def test_edit_to_the_session_column_is_undone_and_not_saved(self, page, output_root):
        page.table_widget.patch({"session": [(1, "")]})

        page.on_cell_edited(TableEditEvent(model=None, column="session", row=1, value="", old="mouse1/day2"))

        assert list(page.table["session"]) == ["mouse1/day1", "mouse1/day2", "mouse2_day1"]
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\nmouse1/day1\nmouse1/day2\nmouse2_day1\n"

    def test_trash_icon_deletes_its_row_and_saves(self, page, output_root):
        page.add_column(name="subject")
        page.table_widget.patch({"subject": [(0, "mouse1"), (2, "mouse2")]})

        page.on_cell_clicked(CellClickEvent(model=None, column="delete", row=1))

        expected = pd.DataFrame({"session": ["mouse1/day1", "mouse2_day1"], "subject": ["mouse1", "mouse2"]})
        pd.testing.assert_frame_equal(page.table, expected)
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)

    def test_clicking_a_cell_deletes_nothing(self, page):
        page.on_cell_clicked(CellClickEvent(model=None, column="session", row=1))

        assert list(page.table["session"]) == ["mouse1/day1", "mouse1/day2", "mouse2_day1"]

    def test_reopening_keeps_saved_columns_and_adds_newly_selected_sessions(
        self, page, input_root, output_root, compare_by
    ):
        page.add_column(name="subject")

        reopened = GroupLabelingPage(
            input_root_folder=str(input_root),
            output_root_folder=str(output_root),
            session_folders=[str(input_root / "mouse3_day1")],
            compare_by=compare_by,
        )

        expected = pd.DataFrame(
            {"session": ["mouse1/day1", "mouse1/day2", "mouse2_day1", "mouse3_day1"], "subject": ["", "", "", ""]}
        )
        pd.testing.assert_frame_equal(reopened.table, expected)


class TestGroupsSection:
    @pytest.fixture
    def page_with_treatment(self, page):
        page.add_column(name="treatment")
        page.table_widget.patch({"treatment": [(0, "saline"), (1, "drug")]})
        page.on_cell_edited(TableEditEvent(model=None, column="treatment", row=1, value="drug", old=""))
        return page

    def test_offers_each_added_column_to_compare_by(self, page, compare_by):
        page.add_column(name="subject")
        page.add_column(name="treatment")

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
        page_with_treatment.table_widget.patch({"treatment": [(2, "saline")]})

        page_with_treatment.on_cell_edited(
            TableEditEvent(model=None, column="treatment", row=2, value="saline", old="")
        )

        assert page_with_treatment.groups_preview.object == (
            "2 group(s) from the 3 selected session(s):\n\n- drug: 1 session(s)\n- saline: 2 session(s)"
        )

    def test_removing_the_chosen_column_clears_the_choice(self, page_with_treatment, compare_by):
        compare_by.value = "treatment"

        page_with_treatment.remove_column(name="treatment")

        assert compare_by.options == {"None": ""}
        assert compare_by.value == ""
        assert page_with_treatment.groups_preview.object == "Choose a column to see the groups it makes."
