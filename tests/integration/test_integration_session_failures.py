"""A session that fails in a step leaves the step's other sessions to finish."""

import shutil
from pathlib import Path

import pytest

from guppy.testing.api import locate_run_folder, step1, step2, step3, step4
from guppy.utils.completed_steps import read_completed_steps
from guppy.utils.session_failures import SessionFailureError
from guppy.utils.utils import parse_run_name
from guppy_test_data import STUBBED_TESTING_DATA

from .integration_helpers import REPRESENTATIVE_SESSIONS


@pytest.fixture
def two_read_sessions(tmp_path):
    """Two copies of the stubbed CSV session, labelled and read through step 2."""
    config = REPRESENTATIVE_SESSIONS["csv"]
    sessions = []
    for session_name in ["session_a", "session_b"]:
        session = tmp_path / session_name
        shutil.copytree(STUBBED_TESTING_DATA / config["session_subdir"], session)
        sessions.append(str(session))
    step1(
        base_dir=str(tmp_path),
        selected_folders=sessions,
        store_id_to_store_label=config["store_id_to_store_label"],
        npm_timestamp_column_name=None,
        npm_time_unit=None,
        npm_split_events=None,
    )
    selected_runs = {session: [parse_run_name(locate_run_folder(session=session))] for session in sessions}
    step2(
        base_dir=str(tmp_path),
        selected_folders=sessions,
        npm_timestamp_column_name=None,
        npm_time_unit=None,
        npm_split_events=None,
        selected_runs=selected_runs,
    )
    return {"base_dir": str(tmp_path), "sessions": sessions, "selected_runs": selected_runs}


@pytest.fixture
def step_arguments(two_read_sessions):
    return {
        "base_dir": two_read_sessions["base_dir"],
        "selected_folders": two_read_sessions["sessions"],
        "npm_timestamp_column_name": None,
        "npm_time_unit": None,
        "npm_split_events": None,
        "selected_runs": two_read_sessions["selected_runs"],
    }


def test_preprocess_finishes_the_sessions_after_a_failing_one(two_read_sessions, step_arguments):
    session_a, session_b = two_read_sessions["sessions"]
    run_folder_a = Path(locate_run_folder(session=session_a))
    run_folder_b = Path(locate_run_folder(session=session_b))
    # Session A, the first to run, loses its raw control channel.
    (run_folder_a / "Sample_Control_Channel.hdf5").unlink()

    with pytest.raises(SessionFailureError) as exception_info:
        step3(**step_arguments)

    assert list(exception_info.value.failures) == ["session_a"]
    assert str(exception_info.value).startswith(
        "Preprocess failed for 1 of 2 session(s). The other 1 finished.\n" "[session_a] FileNotFoundError: HDF5 file "
    )
    assert (run_folder_b / "z_score_region.hdf5").exists()
    assert "preprocess" in read_completed_steps(folder=str(run_folder_b))
    assert "preprocess" not in read_completed_steps(folder=str(run_folder_a))


def test_psth_finishes_the_sessions_after_a_failing_one(two_read_sessions, step_arguments):
    session_a, session_b = two_read_sessions["sessions"]
    run_folder_a = Path(locate_run_folder(session=session_a))
    run_folder_b = Path(locate_run_folder(session=session_b))
    step3(**step_arguments)
    # Session A, the first to run, loses its corrected timestamps.
    (run_folder_a / "timeCorrection_region.hdf5").unlink()

    with pytest.raises(SessionFailureError) as exception_info:
        step4(**step_arguments)

    assert list(exception_info.value.failures) == ["session_a"]
    assert str(exception_info.value).startswith(
        "PSTH Computation failed for 1 of 2 session(s). The other 1 finished.\n"
        "[session_a] FileNotFoundError: HDF5 file "
    )
    assert (run_folder_b / "ttl_region_z_score_region.h5").exists()
    assert "psth" in read_completed_steps(folder=str(run_folder_b))
    assert "psth" not in read_completed_steps(folder=str(run_folder_a))
