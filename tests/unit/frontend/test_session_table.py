import pandas as pd
import pytest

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

    def test_add_column_offers_it_for_filling_and_removing(self, page):
        page.new_column_name.value = " subject "

        page.add_column_from_widgets()

        assert list(page.table.columns) == ["session", "subject"]
        assert list(page.table["subject"]) == ["", "", ""]
        assert page.fill_column_select.options == ["subject"]
        assert page.remove_column_select.options == ["subject"]
        assert page.new_column_name.value == ""

    @pytest.mark.parametrize("name, message", [("", "Type a name"), ("session", "already has a column")])
    def test_add_column_rejects_blank_and_existing_names(self, page, name, message):
        with pytest.raises(ValueError, match=message):
            page.add_column(name=name)

    def test_fill_checked_rows_writes_the_value_into_those_rows_only(self, page):
        page.add_column(name="subject")
        page.table_widget.selection = [0, 1]
        page.fill_column_select.value = "subject"
        page.fill_value.value = "mouse1"

        page.fill_checked_rows()

        assert list(page.table["subject"]) == ["mouse1", "mouse1", ""]

    def test_fill_with_no_checked_rows_is_refused(self, page):
        page.add_column(name="subject")

        with pytest.raises(ValueError, match="Check the rows to fill first"):
            page.fill_checked_rows()

    def test_delete_checked_rows_removes_them_and_their_values(self, page):
        page.add_column(name="subject")
        page.table_widget.selection = [0, 2]
        page.fill_column_select.value = "subject"
        page.fill_value.value = "mouse1"
        page.fill_checked_rows()
        page.table_widget.selection = [1, 2]

        page.delete_checked_rows()

        expected = pd.DataFrame({"session": ["mouse1/day1"], "subject": ["mouse1"]})
        pd.testing.assert_frame_equal(page.table, expected)
        assert page.table_widget.selection == []

    def test_deleted_rows_leave_the_file_only_on_save(self, page, output_root):
        page.table_widget.selection = [0]
        page.delete_checked_rows()
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\nmouse1/day1\nmouse1/day2\nmouse2_day1\n"

        page.save()

        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\nmouse1/day2\nmouse2_day1\n"

    def test_delete_with_no_checked_rows_is_refused(self, page):
        with pytest.raises(ValueError, match="Check the rows to delete first"):
            page.delete_checked_rows()

    def test_remove_column(self, page):
        page.add_column(name="subject")
        page.add_column(name="sex")
        page.remove_column_select.value = "subject"

        page.remove_column_from_widgets()

        assert list(page.table.columns) == ["session", "sex"]
        assert page.fill_column_select.options == ["sex"]

    def test_edits_reach_disk_only_on_save(self, page, output_root):
        saved = []
        page.on_saved = lambda: saved.append(True)
        page.add_column(name="sex")
        page.table_widget.selection = [2]
        page.fill_column_select.value = "sex"
        page.fill_value.value = "F"
        page.fill_checked_rows()
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\nmouse1/day1\nmouse1/day2\nmouse2_day1\n"

        page.save()

        expected = pd.DataFrame({"session": ["mouse1/day1", "mouse1/day2", "mouse2_day1"], "sex": ["", "", "F"]})
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)
        assert saved == [True]

    def test_reopening_keeps_saved_columns_and_adds_newly_selected_sessions(
        self, panel_extension, page, input_root, output_root
    ):
        page.add_column(name="subject")
        page.save()

        reopened = SessionTablePage(
            input_root_folder=str(input_root),
            output_root_folder=str(output_root),
            session_folders=[str(input_root / "mouse3_day1")],
        )

        expected = pd.DataFrame(
            {"session": ["mouse1/day1", "mouse1/day2", "mouse2_day1", "mouse3_day1"], "subject": ["", "", "", ""]}
        )
        pd.testing.assert_frame_equal(reopened.table, expected)
