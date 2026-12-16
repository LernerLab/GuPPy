from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import pytest

from guppy.frontend.group_labeling import GroupLabelingPage, merge_shown_rows
from guppy.utils.completed_steps import read_completed_steps
from guppy.utils.session_table import SESSION_TABLE_FILENAME, read_session_table
from guppy.utils.stores_list import write_stores_list
from guppy.utils.utils import run_folder_for_run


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
def group_by(panel_extension):
    return pn.widgets.MultiChoice(name="Group By", options=[], value=[])


@pytest.fixture
def unit_of_analysis(panel_extension):
    return pn.widgets.Select(name="Unit of Analysis", options=["Session"], value="Session")


@pytest.fixture
def selected_runs(session_folders):
    """Run ``1`` of the first session and runs ``1`` and ``2`` of the second; none of the third."""
    return {session_folders[0]: ["1"], session_folders[1]: ["1", "2"]}


@pytest.fixture
def selected_run_folders(input_root, output_root, selected_runs):
    """The selected runs' folders, on disk as the homepage only selects runs that exist."""
    run_folders = []
    for session, run_names in selected_runs.items():
        for run_name in run_names:
            run_folder = run_folder_for_run(
                session, run_name, output_root_folder=str(output_root), input_root_folder=str(input_root)
            )
            Path(run_folder).mkdir(parents=True, exist_ok=True)
            run_folders.append(run_folder)
    return run_folders


@pytest.fixture
def saves():
    """Each time the page reports saving the table."""
    return []


@pytest.fixture
def page(
    input_root, output_root, session_folders, selected_runs, selected_run_folders, group_by, unit_of_analysis, saves
):
    return GroupLabelingPage(
        on_saved=lambda: saves.append(True),
        input_root_folder=str(input_root),
        output_root_folder=str(output_root),
        session_folders=session_folders,
        selected_runs=selected_runs,
        group_by=group_by,
        unit_of_analysis=unit_of_analysis,
    )


SESSIONS = ["mouse1/day1", "mouse1/day2", "mouse2_day1"]
RUN_NAMES = ["1", "1, 2", ""]


def grid_table(*, recording_sites: tuple[str, ...] = ("", "", ""), **columns: list[str]) -> dict:
    """The grid's contents with the three sessions, their run names, recording sites and the given columns.

    This is what the browser sends; no run is labeled unless ``recording_sites`` says otherwise.
    """
    headers = ["session", "run name", "recording sites", *columns]
    rows = [
        [session, RUN_NAMES[i], recording_sites[i], *(values[i] for values in columns.values())]
        for i, session in enumerate(SESSIONS)
    ]
    return {"headers": headers, "rows": rows}


class TestGroupLabelingPage:
    def test_opening_records_the_step_in_each_selected_run(self, page, selected_run_folders):
        for run_folder in selected_run_folders:
            assert "label_groups" in read_completed_steps(folder=run_folder)

    def test_an_edit_records_the_step_again_and_reports_the_save(self, page, selected_run_folders, saves):
        opened_at = read_completed_steps(folder=selected_run_folders[0])["label_groups"]

        page.spreadsheet.table = grid_table(subject=["", "", ""])

        assert read_completed_steps(folder=selected_run_folders[0])["label_groups"] >= opened_at
        assert saves == [True, True]

    def test_opening_creates_the_table_on_disk(self, page, output_root):
        assert (output_root / SESSION_TABLE_FILENAME).read_text() == "session\nmouse1/day1\nmouse1/day2\nmouse2_day1\n"
        assert list(page.table["session"]) == SESSIONS

    def test_grid_shows_the_sessions_their_run_names_and_recording_sites_read_only(self, page):
        assert page.spreadsheet.table == {
            "headers": ["session", "run name", "recording sites"],
            "rows": [["mouse1/day1", "1", ""], ["mouse1/day2", "1, 2", ""], ["mouse2_day1", "", ""]],
        }
        assert page.spreadsheet.read_only_columns == 3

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
            "headers": ["session", "run name", "recording sites", "subject"],
            "rows": [["mouse1/day1", "1", "", "mouse1"], ["mouse2_day1", "", "", "mouse2"]],
        }

        expected = pd.DataFrame({"session": ["mouse1/day1", "mouse2_day1"], "subject": ["mouse1", "mouse2"]})
        pd.testing.assert_frame_equal(page.table, expected)
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)

    def test_reopening_keeps_saved_columns_and_adds_newly_selected_sessions(
        self, page, input_root, output_root, group_by, unit_of_analysis
    ):
        page.spreadsheet.table = grid_table(subject=["", "", ""])

        reopened = GroupLabelingPage(
            input_root_folder=str(input_root),
            output_root_folder=str(output_root),
            session_folders=[str(input_root / "mouse3_day1")],
            selected_runs={},
            group_by=group_by,
            unit_of_analysis=unit_of_analysis,
        )

        expected = pd.DataFrame({"session": [*SESSIONS, "mouse3_day1"], "subject": ["", "", "", ""]})
        pd.testing.assert_frame_equal(reopened.table, expected)


class TestGroupByColumns:
    @pytest.fixture
    def page_with_facts(self, page):
        page.spreadsheet.table = grid_table(treatment=["saline", "drug", ""], sex=["F", "", "M"])
        return page

    def test_offers_run_name_and_each_added_column_to_group_by(self, page, group_by):
        page.spreadsheet.table = grid_table(subject=["", "", ""], treatment=["", "", ""])

        assert group_by.options == ["run name", "subject", "treatment"]

    def test_nothing_is_flagged_until_a_column_is_chosen(self, page_with_facts):
        assert page_with_facts.spreadsheet.flagged_cells == {"recording sites": []}

    def test_flags_empty_cells_of_each_chosen_column(self, page_with_facts, group_by):
        group_by.value = ["treatment", "sex"]

        assert page_with_facts.spreadsheet.flagged_cells == {"treatment": [2], "sex": [1], "recording sites": []}
        assert page_with_facts.spreadsheet.flag_kinds == {
            "treatment": "missing",
            "sex": "missing",
            "recording sites": "mixed sites",
        }

    def test_legend_counts_the_sessions_missing_a_value(self, page_with_facts, group_by):
        group_by.value = ["treatment", "sex"]

        assert page_with_facts.legend.visible
        assert "2 sessions need a value for Group Analysis" in page_with_facts.legend.object
        assert "mix recording sites" not in page_with_facts.legend.object

    def test_legend_is_hidden_with_nothing_flagged(self, page_with_facts, group_by):
        group_by.value = ["treatment"]
        page_with_facts.spreadsheet.table = grid_table(treatment=["saline", "drug", "vehicle"], sex=["F", "", "M"])

        assert not page_with_facts.legend.visible

    def test_filling_a_cell_updates_the_flags(self, page_with_facts, group_by):
        group_by.value = ["treatment"]

        page_with_facts.spreadsheet.table = grid_table(treatment=["saline", "drug", "vehicle"], sex=["F", "", "M"])

        assert page_with_facts.spreadsheet.flagged_cells == {"treatment": [], "recording sites": []}

    def test_unselected_sessions_are_not_flagged(self, page, input_root, output_root, group_by, unit_of_analysis):
        page.spreadsheet.table = grid_table(treatment=["saline", "", "drug"])
        group_by.value = ["treatment"]

        one_session = GroupLabelingPage(
            input_root_folder=str(input_root),
            output_root_folder=str(output_root),
            session_folders=[str(input_root / "mouse1" / "day1")],
            selected_runs={},
            group_by=group_by,
            unit_of_analysis=unit_of_analysis,
        )

        assert one_session.spreadsheet.flagged_cells == {"treatment": [], "recording sites": []}

    def test_deleting_a_chosen_column_drops_only_it_from_the_choice(self, page_with_facts, group_by):
        group_by.value = ["treatment", "sex"]

        page_with_facts.spreadsheet.table = grid_table(sex=["F", "", "M"])

        assert group_by.value == ["sex"]

    def test_grouping_by_run_name_flags_sessions_without_a_selected_run(self, page, group_by):
        group_by.value = ["run name"]

        assert page.spreadsheet.flagged_cells == {"run name": [2], "recording sites": []}

    def test_run_names_are_not_saved_in_the_table(self, page, output_root):
        page.spreadsheet.table = grid_table(subject=["mouse1", "mouse1", "mouse2"])

        assert (output_root / SESSION_TABLE_FILENAME).read_text() == (
            "session,subject\nmouse1/day1,mouse1\nmouse1/day2,mouse1\nmouse2_day1,mouse2\n"
        )


class TestUnitOfAnalysis:
    @pytest.fixture
    def page_with_facts(self, page):
        page.spreadsheet.table = grid_table(subject=["m1", "m1", ""], treatment=["saline", "saline", "drug"])
        return page

    def test_offers_the_session_and_the_columns_not_grouped_by(self, page_with_facts, group_by, unit_of_analysis):
        group_by.value = ["treatment"]

        assert unit_of_analysis.options == ["Session", "subject"]

    def test_grouping_by_the_chosen_column_falls_back_to_the_session(self, page_with_facts, group_by, unit_of_analysis):
        unit_of_analysis.value = "treatment"

        group_by.value = ["treatment"]

        assert unit_of_analysis.value == "Session"

    def test_flags_empty_cells_of_the_chosen_column(self, page_with_facts, group_by, unit_of_analysis):
        group_by.value = ["treatment"]

        unit_of_analysis.value = "subject"

        assert page_with_facts.spreadsheet.flagged_cells == {"treatment": [], "subject": [2], "recording sites": []}
        assert "1 session needs a value for Group Analysis" in page_with_facts.legend.object


class TestRecordingSites:
    @pytest.fixture
    def labeled_page(self, input_root, output_root, session_folders, selected_runs, group_by, unit_of_analysis):
        """The page once Step 1 has labeled day 1's run at dms and day 2's runs at dms, then at dls and dms."""
        labels = {
            "mouse1/day1/output_1": ["control_dms", "signal_dms", "rewarded"],
            "mouse1/day2/output_1": ["control_dms", "signal_dms", "rewarded"],
            "mouse1/day2/output_2": ["control_dls", "signal_dls", "control_dms", "signal_dms", "rewarded"],
        }
        for run_folder, store_labels in labels.items():
            (output_root / run_folder).mkdir(parents=True)
            write_stores_list(run_folder=output_root / run_folder, store_array=np.array([store_labels, store_labels]))
        return GroupLabelingPage(
            input_root_folder=str(input_root),
            output_root_folder=str(output_root),
            session_folders=session_folders,
            selected_runs=selected_runs,
            group_by=group_by,
            unit_of_analysis=unit_of_analysis,
        )

    def test_shows_the_sites_of_each_sessions_labeled_runs(self, labeled_page):
        assert [row[2] for row in labeled_page.spreadsheet.table["rows"]] == ["dms", "dls, dms", ""]

    def test_flags_the_sites_of_a_group_whose_members_record_from_different_sites(self, labeled_page, group_by):
        labeled_page.spreadsheet.table = grid_table(
            recording_sites=("dms", "dls, dms", ""), treatment=["saline", "saline", ""]
        )

        group_by.value = ["treatment"]

        assert labeled_page.spreadsheet.flagged_cells["recording sites"] == [0, 1]
        assert (
            "2 sessions are in groups that mix recording sites, which cannot be averaged" in labeled_page.legend.object
        )

    def test_flags_nothing_when_each_groups_members_share_their_sites(self, labeled_page, group_by):
        group_by.value = ["run name"]

        assert labeled_page.spreadsheet.flagged_cells["recording sites"] == []

    def test_recording_sites_are_not_saved_in_the_table(self, labeled_page, output_root):
        labeled_page.spreadsheet.table = grid_table(
            recording_sites=("dms", "dls, dms", ""), subject=["mouse1", "mouse1", "mouse2"]
        )

        assert (output_root / SESSION_TABLE_FILENAME).read_text() == (
            "session,subject\nmouse1/day1,mouse1\nmouse1/day2,mouse1\nmouse2_day1,mouse2\n"
        )


class TestMergeShownRows:
    @pytest.fixture
    def table(self):
        return pd.DataFrame({"session": ["a", "b", "c"], "subject": ["m1", "m2", "m3"], "sex": ["F", "M", "F"]})

    def test_cell_edit_keeps_the_rows_not_shown(self, table):
        shown = pd.DataFrame({"session": ["a", "c"], "subject": ["m1", "m9"], "sex": ["F", "F"]})

        merged = merge_shown_rows(table=table, shown=shown, previous_sessions=["a", "c"])

        expected = pd.DataFrame({"session": ["a", "b", "c"], "subject": ["m1", "m2", "m9"], "sex": ["F", "M", "F"]})
        pd.testing.assert_frame_equal(merged, expected)

    def test_renamed_column_keeps_its_values_in_the_rows_not_shown(self, table):
        shown = pd.DataFrame({"session": ["a"], "animal": ["m1"], "sex": ["F"]})

        merged = merge_shown_rows(table=table, shown=shown, previous_sessions=["a"])

        expected = pd.DataFrame({"session": ["a", "b", "c"], "animal": ["m1", "m2", "m3"], "sex": ["F", "M", "F"]})
        pd.testing.assert_frame_equal(merged, expected)

    def test_inserted_column_is_empty_in_the_rows_not_shown(self, table):
        shown = pd.DataFrame({"session": ["a"], "subject": ["m1"], "day": ["1"], "sex": ["F"]})

        merged = merge_shown_rows(table=table, shown=shown, previous_sessions=["a"])

        expected = pd.DataFrame(
            {"session": ["a", "b", "c"], "subject": ["m1", "m2", "m3"], "day": ["1", "", ""], "sex": ["F", "M", "F"]}
        )
        pd.testing.assert_frame_equal(merged, expected)

    def test_deleted_column_is_dropped_from_the_rows_not_shown(self, table):
        shown = pd.DataFrame({"session": ["a"], "sex": ["F"]})

        merged = merge_shown_rows(table=table, shown=shown, previous_sessions=["a"])

        expected = pd.DataFrame({"session": ["a", "b", "c"], "sex": ["F", "M", "F"]})
        pd.testing.assert_frame_equal(merged, expected)

    def test_deleted_row_is_dropped_and_the_rows_not_shown_are_kept(self, table):
        shown = pd.DataFrame({"session": ["c"], "subject": ["m3"], "sex": ["F"]})

        merged = merge_shown_rows(table=table, shown=shown, previous_sessions=["a", "c"])

        expected = pd.DataFrame({"session": ["b", "c"], "subject": ["m2", "m3"], "sex": ["M", "F"]})
        pd.testing.assert_frame_equal(merged, expected)


class TestUnselectedSessions:
    @pytest.fixture
    def page_of_one_session(self, page, input_root, output_root, group_by, unit_of_analysis):
        """The page reopened with only ``mouse1/day1`` selected, over a table that lists all three sessions."""
        page.spreadsheet.table = grid_table(subject=["mouse1", "mouse1", "mouse2"])
        return GroupLabelingPage(
            input_root_folder=str(input_root),
            output_root_folder=str(output_root),
            session_folders=[str(input_root / "mouse1" / "day1")],
            selected_runs={str(input_root / "mouse1" / "day1"): ["1"]},
            group_by=group_by,
            unit_of_analysis=unit_of_analysis,
        )

    def test_grid_shows_only_the_selected_sessions(self, page_of_one_session):
        assert page_of_one_session.spreadsheet.table == {
            "headers": ["session", "run name", "recording sites", "subject"],
            "rows": [["mouse1/day1", "1", "", "mouse1"]],
        }

    def test_edits_keep_the_rows_of_unselected_sessions(self, page_of_one_session, output_root):
        page_of_one_session.spreadsheet.table = {
            "headers": ["session", "run name", "recording sites", "animal"],
            "rows": [["mouse1/day1", "1", "", "mouse1"]],
        }
        page_of_one_session.spreadsheet.table = {
            "headers": ["session", "run name", "recording sites", "animal", "sex"],
            "rows": [["mouse1/day1", "1", "", "mouse1", "F"]],
        }

        expected = pd.DataFrame({"session": SESSIONS, "animal": ["mouse1", "mouse1", "mouse2"], "sex": ["F", "", ""]})
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)

    def test_deleting_a_row_keeps_the_rows_of_unselected_sessions(self, page_of_one_session, output_root):
        page_of_one_session.spreadsheet.table = {
            "headers": ["session", "run name", "recording sites", "subject"],
            "rows": [],
        }

        expected = pd.DataFrame({"session": ["mouse1/day2", "mouse2_day1"], "subject": ["mouse1", "mouse2"]})
        pd.testing.assert_frame_equal(read_session_table(output_root_folder=str(output_root)), expected)
