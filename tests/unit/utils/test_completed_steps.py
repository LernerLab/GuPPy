import json
from datetime import UTC, datetime

import pytest

from guppy.utils.completed_steps import (
    COMPLETED_STEPS_FILENAME,
    StepSummary,
    clear_step_completion,
    read_completed_steps,
    read_group_completed_steps,
    record_step_completion,
    summarize_step,
)
from guppy.utils.utils import GroupMember, write_group_members


def at_hour(hour: int) -> datetime:
    return datetime(2026, 12, 1, hour, 0, tzinfo=UTC)


def write_record(folder, record: dict[str, datetime]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / COMPLETED_STEPS_FILENAME).open("w") as record_file:
        json.dump({step: finished_at.isoformat() for step, finished_at in record.items()}, record_file)


@pytest.fixture
def run_folders(tmp_path):
    folders = [tmp_path / "session1" / "output_1", tmp_path / "session2" / "output_1"]
    for folder in folders:
        folder.mkdir(parents=True)
    return folders


class TestReadCompletedSteps:
    def test_folder_without_record(self, tmp_path):
        assert read_completed_steps(folder=str(tmp_path)) == {}

    def test_reads_finishing_times(self, tmp_path):
        write_record(tmp_path, {"label_stores": at_hour(9), "read_raw_data": at_hour(10)})
        assert read_completed_steps(folder=str(tmp_path)) == {
            "label_stores": at_hour(9),
            "read_raw_data": at_hour(10),
        }


class TestRecordStepCompletion:
    def test_records_in_every_folder(self, run_folders):
        before = datetime.now().astimezone()
        record_step_completion(folders=[str(folder) for folder in run_folders], step="preprocess")
        after = datetime.now().astimezone()
        for folder in run_folders:
            (step,) = read_completed_steps(folder=str(folder))
            assert step == "preprocess"
            assert before <= read_completed_steps(folder=str(folder))["preprocess"] <= after

    def test_keeps_other_steps(self, tmp_path):
        write_record(tmp_path, {"label_stores": at_hour(9)})
        record_step_completion(folders=[str(tmp_path)], step="read_raw_data")
        completed_steps = read_completed_steps(folder=str(tmp_path))
        assert sorted(completed_steps) == ["label_stores", "read_raw_data"]
        assert completed_steps["label_stores"] == at_hour(9)


class TestClearStepCompletion:
    def test_removes_only_that_step(self, tmp_path):
        write_record(tmp_path, {"label_stores": at_hour(9), "read_raw_data": at_hour(10)})
        clear_step_completion(folders=[str(tmp_path)], step="read_raw_data")
        assert read_completed_steps(folder=str(tmp_path)) == {"label_stores": at_hour(9)}

    def test_folder_without_record_stays_without_one(self, tmp_path):
        clear_step_completion(folders=[str(tmp_path)], step="read_raw_data")
        assert not (tmp_path / COMPLETED_STEPS_FILENAME).exists()


class TestReadGroupCompletedSteps:
    def test_merges_latest_member_times_with_group_steps(self, tmp_path, run_folders):
        write_record(run_folders[0], {"psth": at_hour(10), "preprocess": at_hour(9)})
        write_record(run_folders[1], {"psth": at_hour(12)})
        group_folder = tmp_path / "control_group"
        group_folder.mkdir()
        write_group_members(
            group_folder=str(group_folder), members=[GroupMember(run_folder=str(f)) for f in run_folders]
        )
        write_record(group_folder, {"label_groups": at_hour(8), "group_analysis": at_hour(11)})

        assert read_group_completed_steps(group_folder=str(group_folder)) == {
            "preprocess": at_hour(9),
            "psth": at_hour(12),
            "label_groups": at_hour(8),
            "group_analysis": at_hour(11),
        }


class TestSummarizeStep:
    def test_no_folders(self):
        assert summarize_step(step="preprocess", folders_completed_steps=[]) == StepSummary(
            completed_count=0, folder_count=0, finished_at=None, newer_upstream_step=None
        )

    def test_finished_nowhere(self):
        summary = summarize_step(step="preprocess", folders_completed_steps=[{"read_raw_data": at_hour(9)}])
        assert summary == StepSummary(completed_count=0, folder_count=1, finished_at=None, newer_upstream_step=None)

    def test_finished_in_some_folders_reports_latest_time(self):
        summary = summarize_step(
            step="preprocess",
            folders_completed_steps=[
                {"read_raw_data": at_hour(8), "preprocess": at_hour(9)},
                {"read_raw_data": at_hour(8), "preprocess": at_hour(11)},
                {"read_raw_data": at_hour(8)},
            ],
        )
        assert summary == StepSummary(
            completed_count=2, folder_count=3, finished_at=at_hour(11), newer_upstream_step=None
        )

    def test_direct_upstream_rerun_makes_it_out_of_date(self):
        summary = summarize_step(
            step="psth", folders_completed_steps=[{"preprocess": at_hour(12), "psth": at_hour(10)}]
        )
        assert summary.newer_upstream_step == "preprocess"

    def test_indirect_upstream_rerun_makes_it_out_of_date(self):
        # Read Raw Data reran after PSTH, but Preprocess has not caught up, so PSTH is two steps behind.
        summary = summarize_step(
            step="psth",
            folders_completed_steps=[{"read_raw_data": at_hour(12), "preprocess": at_hour(9), "psth": at_hour(10)}],
        )
        assert summary.newer_upstream_step == "read_raw_data"

    def test_reports_most_recent_newer_upstream_step(self):
        summary = summarize_step(
            step="psth",
            folders_completed_steps=[
                {"preprocess": at_hour(11), "psth": at_hour(10)},
                {"preprocess": at_hour(9), "remove_artifacts": at_hour(13), "psth": at_hour(10)},
            ],
        )
        assert summary.newer_upstream_step == "remove_artifacts"

    def test_unrelated_newer_step_does_not_make_it_out_of_date(self):
        summary = summarize_step(
            step="psth",
            folders_completed_steps=[{"preprocess": at_hour(9), "psth": at_hour(10), "tonic_analysis": at_hour(12)}],
        )
        assert summary.newer_upstream_step is None

    def test_upstream_rerun_in_folder_without_the_step_is_ignored(self):
        summary = summarize_step(
            step="psth",
            folders_completed_steps=[{"preprocess": at_hour(9), "psth": at_hour(10)}, {"preprocess": at_hour(12)}],
        )
        assert summary.newer_upstream_step is None
