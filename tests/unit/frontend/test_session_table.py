import pandas as pd
import pytest
from panel.models.tabulator import CellClickEvent, TableEditEvent

from guppy.frontend.session_table import SessionTablePage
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
def page(panel_extension, input_root, output_root, session_folders):
    return SessionTablePage(
        input_root_folder=str(input_root), output_root_folder=str(output_root), session_folders=session_folders
    )


class TestSessionTablePage:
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
        saved = []
        page.on_saved = lambda: saved.append(True)
        page.add_column(name="sex")
        page.table_widget.patch({"sex": [(2, "F")]})

        page.on_cell_edited(TableEditEvent(model=None, column="sex", row=2, value="F", old=""))

        expected = pd.DataFrame({"session": ["mouse1/day1", "mouse1/day2", "mouse2_day1"], "sex": ["", "", "F"]})
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)
        assert saved == [True, True]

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
        self, panel_extension, page, input_root, output_root
    ):
        page.add_column(name="subject")

        reopened = SessionTablePage(
            input_root_folder=str(input_root),
            output_root_folder=str(output_root),
            session_folders=[str(input_root / "mouse3_day1")],
        )

        expected = pd.DataFrame(
            {"session": ["mouse1/day1", "mouse1/day2", "mouse2_day1", "mouse3_day1"], "subject": ["", "", "", ""]}
        )
        pd.testing.assert_frame_equal(reopened.table, expected)
