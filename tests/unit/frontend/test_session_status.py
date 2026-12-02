import json

import pandas as pd
import pytest

from guppy.frontend.session_status import SessionStatusTable, build_session_status_table

STEP_TITLES = {"read_raw_data": "Read Raw Data", "preprocess": "Preprocess", "psth": "PSTH Computation"}


def write_record(*, run_folder, record):
    run_folder.mkdir(parents=True)
    (run_folder / "completed_steps.json").write_text(json.dumps(record))


@pytest.fixture
def input_root_folder(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def run_folders_by_session(tmp_path, input_root_folder):
    """Three sessions: one processed through PSTH, one rerun upstream of PSTH, and one with no runs.

    Records hold naive times, which read as local time, so the table shows them unchanged.
    """
    output_root_folder = tmp_path / "output"
    finished = output_root_folder / "mouse1" / "day1" / "output_1"
    write_record(
        run_folder=finished,
        record={
            "read_raw_data": "2026-11-30T09:00:00",
            "preprocess": "2026-11-30T09:05:00",
            "psth": "2026-11-30T09:10:00",
        },
    )
    rerun = output_root_folder / "mouse2_day1" / "output_long_drop"
    write_record(
        run_folder=rerun,
        record={
            "read_raw_data": "2026-11-30T09:00:00",
            "preprocess": "2026-12-01T14:30:00",
            "psth": "2026-11-30T09:10:00",
        },
    )
    unread = output_root_folder / "mouse2_day1" / "output_1"
    unread.mkdir(parents=True)
    return {
        str(input_root_folder / "mouse1" / "day1"): [str(finished)],
        str(input_root_folder / "mouse2_day1"): [str(unread), str(rerun)],
        str(input_root_folder / "mouse3_day1"): [],
    }


def test_build_session_status_table(run_folders_by_session, input_root_folder, tmp_path):
    table = build_session_status_table(
        run_folders_by_session=run_folders_by_session,
        selected_run_folders=[str(tmp_path / "output" / "mouse2_day1" / "output_long_drop")],
        input_root_folder=str(input_root_folder),
        step_titles=STEP_TITLES,
    )

    expected = pd.DataFrame(
        {
            "Session": ["mouse1/day1", "mouse2_day1", "mouse2_day1", "mouse3_day1"],
            "Run": ["1", "1", "long_drop", "No runs yet"],
            "Selected": ["", "", "✓", ""],
            "Read Raw Data": ["✓ 2026-11-30 09:00", "Not run", "✓ 2026-11-30 09:00", "Not run"],
            "Preprocess": ["✓ 2026-11-30 09:05", "Not run", "✓ 2026-12-01 14:30", "Not run"],
            "PSTH Computation": ["✓ 2026-11-30 09:10", "Not run", "⚠ Out of date", "Not run"],
        }
    )
    pd.testing.assert_frame_equal(table, expected)


def test_build_session_status_table_with_no_sessions():
    table = build_session_status_table(
        run_folders_by_session={}, selected_run_folders=[], input_root_folder=None, step_titles=STEP_TITLES
    )

    assert list(table.columns) == ["Session", "Run", "Selected", "Read Raw Data", "Preprocess", "PSTH Computation"]
    assert table.empty


class TestSessionStatusTable:
    @pytest.fixture
    def session_status(self, panel_extension):
        return SessionStatusTable(step_titles=STEP_TITLES, styles={})

    def test_starts_empty_with_a_column_per_step(self, session_status):
        assert list(session_status.table.value.columns) == [
            "Session",
            "Run",
            "Selected",
            "Read Raw Data",
            "Preprocess",
            "PSTH Computation",
        ]
        assert session_status.table.value.empty
        assert session_status.card.title == "Session Status"

    def test_show_fills_the_table(self, session_status, run_folders_by_session, input_root_folder):
        session_status.show(
            run_folders_by_session=run_folders_by_session,
            selected_run_folders=[],
            input_root_folder=str(input_root_folder),
        )

        assert session_status.table.value["Run"].tolist() == ["1", "1", "long_drop", "No runs yet"]
        assert session_status.table.value["PSTH Computation"].tolist() == [
            "✓ 2026-11-30 09:10",
            "Not run",
            "⚠ Out of date",
            "Not run",
        ]
