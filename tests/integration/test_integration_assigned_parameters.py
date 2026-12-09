"""Sessions assigned different parameters run through Steps 3 and 4 together."""

import json
import shutil
from pathlib import Path

import h5py
import pytest

from guppy.testing.api import (
    assign_parameters,
    default_output_root_folder,
    step1,
    step2,
    step3,
    step4,
)
from guppy_test_data import STUBBED_TESTING_DATA

STORE_ID_TO_STORE_LABEL = {
    "Sample_Control_Channel": "control_region",
    "Sample_Signal_Channel": "signal_region",
    "Sample_TTL": "ttl",
}


@pytest.fixture
def read_sessions(tmp_path):
    """Two copies of one CSV session, labeled under run name ``default`` and read by Step 2."""
    source = Path(str(STUBBED_TESTING_DATA)) / "csv" / "sample_data_csv_1"
    session_a = tmp_path / "session_a"
    session_b = tmp_path / "session_b"
    shutil.copytree(source, session_a)
    shutil.copytree(source, session_b)
    base_dir = str(tmp_path)
    sessions = [str(session_a), str(session_b)]
    selected_runs = {session: ["default"] for session in sessions}
    step1(
        base_dir=base_dir,
        selected_folders=sessions,
        store_id_to_store_label=STORE_ID_TO_STORE_LABEL,
        run_name="default",
    )
    step2(base_dir=base_dir, selected_folders=sessions, selected_runs=selected_runs)
    output_root_folder = Path(default_output_root_folder(base_dir=base_dir))
    return {
        "base_dir": base_dir,
        "sessions": sessions,
        "selected_runs": selected_runs,
        "run_a": output_root_folder / "session_a" / "output_default",
        "run_b": output_root_folder / "session_b" / "output_default",
    }


@pytest.fixture
def assigned_sessions(read_sessions):
    """``session_a`` assigned a 1 s initial drop, ``session_b`` a 5 s drop with binned metrics."""
    base_dir = read_sessions["base_dir"]
    session_a, session_b = read_sessions["sessions"]
    assign_parameters(
        base_dir=base_dir,
        selected_folders=[session_a],
        selected_runs={session_a: ["default"]},
        parameters={"timeForLightsTurnOn": 1.0},
    )
    assign_parameters(
        base_dir=base_dir,
        selected_folders=[session_b],
        selected_runs={session_b: ["default"]},
        parameters={"timeForLightsTurnOn": 5.0, "computeBinnedMetrics": True, "binnedMetricsWidth": 60},
    )
    return read_sessions


def _first_kept_sample(run_folder: Path) -> int:
    with h5py.File(run_folder / "timeCorrection_region.hdf5", "r") as time_correction:
        return int(time_correction["correctionIndex"][0])


def _parameters_used(run_folder: Path) -> dict[str, object]:
    with (run_folder / "GuPPyParamtersUsed.json").open() as parameters_file:
        return json.load(parameters_file)


def test_step3_preprocesses_each_run_with_its_assigned_parameters(assigned_sessions):
    # The card's 3 s drop applies to neither run.
    step3(
        base_dir=assigned_sessions["base_dir"],
        selected_folders=assigned_sessions["sessions"],
        selected_runs=assigned_sessions["selected_runs"],
        time_for_lights_turn_on=3.0,
        parameter_mode="assigned",
    )

    # The stub samples at about 1017 Hz, so a 1 s drop keeps from sample 1018 and a 5 s drop from 5087.
    assert _first_kept_sample(assigned_sessions["run_a"]) == 1018
    assert _first_kept_sample(assigned_sessions["run_b"]) == 5087
    assert _parameters_used(assigned_sessions["run_a"])["timeForLightsTurnOn"] == 1.0
    assert _parameters_used(assigned_sessions["run_b"])["timeForLightsTurnOn"] == 5.0


def test_live_mode_ignores_the_assigned_parameters(assigned_sessions):
    step3(
        base_dir=assigned_sessions["base_dir"],
        selected_folders=assigned_sessions["sessions"],
        selected_runs=assigned_sessions["selected_runs"],
        time_for_lights_turn_on=3.0,
    )

    assert _first_kept_sample(assigned_sessions["run_a"]) == 3052
    assert _first_kept_sample(assigned_sessions["run_b"]) == 3052


def test_step4_computes_each_run_with_its_assigned_parameters(assigned_sessions):
    common = {
        "base_dir": assigned_sessions["base_dir"],
        "selected_folders": assigned_sessions["sessions"],
        "selected_runs": assigned_sessions["selected_runs"],
        "parameter_mode": "assigned",
    }
    step3(**common)
    step4(**common)

    assert not (assigned_sessions["run_a"] / "binned_metrics_region.csv").exists()
    assert (assigned_sessions["run_b"] / "binned_metrics_region.csv").exists()
    assert _parameters_used(assigned_sessions["run_b"])["binnedMetricsWidth"] == 60


def test_assigned_mode_refuses_unassigned_runs(read_sessions):
    session_a, session_b = read_sessions["sessions"]
    assign_parameters(
        base_dir=read_sessions["base_dir"],
        selected_folders=[session_a],
        selected_runs={session_a: ["default"]},
        parameters={"timeForLightsTurnOn": 1.0},
    )

    with pytest.raises(ValueError, match="have no parameters assigned") as error:
        step3(
            base_dir=read_sessions["base_dir"],
            selected_folders=read_sessions["sessions"],
            selected_runs=read_sessions["selected_runs"],
            parameter_mode="assigned",
        )

    assert str(read_sessions["run_b"]) in str(error.value)
    assert not (read_sessions["run_a"] / "timeCorrection_region.hdf5").exists()
