import shutil
from pathlib import Path

from guppy.testing.api import locate_run_folder, step1, step2, step3, step4
from guppy.utils.completed_steps import read_completed_steps, summarize_step
from guppy.utils.utils import parse_run_name
from guppy_test_data import STUBBED_TESTING_DATA

from .integration_helpers import REPRESENTATIVE_SESSIONS

PIPELINE_STEPS = ["label_stores", "read_raw_data", "preprocess", "psth"]


def test_each_step_records_its_completion_in_order(step4_output_csv):
    completed_steps = read_completed_steps(folder=str(step4_output_csv["output_directory"]))

    # Other tests sharing this session-scoped run may add later steps, so only these four are checked.
    pipeline_steps = sorted(PIPELINE_STEPS, key=lambda step: completed_steps[step])
    assert pipeline_steps == PIPELINE_STEPS


def test_rerunning_preprocess_leaves_psth_out_of_date(tmp_path):
    config = REPRESENTATIVE_SESSIONS["csv"]
    session = tmp_path / "sample_data_csv_1"
    shutil.copytree(Path(str(STUBBED_TESTING_DATA)) / config["session_subdir"], session)
    base_dir = str(tmp_path)

    step1(base_dir=base_dir, selected_folders=[str(session)], store_id_to_store_label=config["store_id_to_store_label"])
    run_folder = locate_run_folder(session=str(session))
    selected_runs = {str(session): [parse_run_name(run_folder)]}
    for step in (step2, step3, step4, step3):
        step(base_dir=base_dir, selected_folders=[str(session)], selected_runs=selected_runs)

    summary = summarize_step(step="psth", folders_completed_steps=[read_completed_steps(folder=run_folder)])
    assert summary.newer_upstream_step == "preprocess"
