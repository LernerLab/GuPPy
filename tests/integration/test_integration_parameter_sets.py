"""Sessions on different run names preprocess together, each with its own run name's parameters."""

import json
import shutil
from pathlib import Path

import h5py
import pytest

from guppy.testing.api import default_output_root_folder, step1, step2, step3, step4
from guppy_test_data import STUBBED_TESTING_DATA

STORE_ID_TO_STORE_LABEL = {
    "Sample_Control_Channel": "control_region",
    "Sample_Signal_Channel": "signal_region",
    "Sample_TTL": "ttl",
}


@pytest.fixture
def prototyped_sessions(tmp_path):
    """Two copies of one CSV session, each prototyped alone under its own run name.

    ``session_a`` runs as ``default`` with a 1 s initial drop, ``session_b`` as ``long_drop``
    with a 5 s drop, which saves one parameter set per run name.
    """
    source = Path(str(STUBBED_TESTING_DATA)) / "csv" / "sample_data_csv_1"
    session_a = tmp_path / "session_a"
    session_b = tmp_path / "session_b"
    shutil.copytree(source, session_a)
    shutil.copytree(source, session_b)
    base_dir = str(tmp_path)
    step1(
        base_dir=base_dir,
        selected_folders=[str(session_a)],
        store_id_to_store_label=STORE_ID_TO_STORE_LABEL,
        run_name="default",
    )
    step1(
        base_dir=base_dir,
        selected_folders=[str(session_b)],
        store_id_to_store_label=STORE_ID_TO_STORE_LABEL,
        run_name="long_drop",
    )
    selected_runs = {str(session_a): ["default"], str(session_b): ["long_drop"]}
    step2(base_dir=base_dir, selected_folders=[str(session_a), str(session_b)], selected_runs=selected_runs)
    step3(
        base_dir=base_dir,
        selected_folders=[str(session_a)],
        selected_runs={str(session_a): ["default"]},
        time_for_lights_turn_on=1.0,
    )
    step3(
        base_dir=base_dir,
        selected_folders=[str(session_b)],
        selected_runs={str(session_b): ["long_drop"]},
        time_for_lights_turn_on=5.0,
    )
    output_root_folder = Path(default_output_root_folder(base_dir=base_dir))
    return {
        "base_dir": base_dir,
        "sessions": [str(session_a), str(session_b)],
        "selected_runs": selected_runs,
        "default_run": output_root_folder / "session_a" / "output_default",
        "long_drop_run": output_root_folder / "session_b" / "output_long_drop",
    }


def _first_kept_sample(run_folder: Path) -> int:
    with h5py.File(run_folder / "timeCorrection_region.hdf5", "r") as time_correction:
        return int(time_correction["correctionIndex"][0])


def _saved_time_for_lights_turn_on(run_folder: Path) -> float:
    with (run_folder / "GuPPyParamtersUsed.json").open() as parameters_file:
        return json.load(parameters_file)["timeForLightsTurnOn"]


def test_step3_preprocesses_each_run_name_with_its_own_parameter_set(prototyped_sessions):
    default_run = prototyped_sessions["default_run"]
    long_drop_run = prototyped_sessions["long_drop_run"]
    # Remove the prototyping output, so what is checked below can only come from the joint run.
    (default_run / "timeCorrection_region.hdf5").unlink()
    (long_drop_run / "timeCorrection_region.hdf5").unlink()

    # The form's 3 s drop belongs to neither run name.
    step3(
        base_dir=prototyped_sessions["base_dir"],
        selected_folders=prototyped_sessions["sessions"],
        selected_runs=prototyped_sessions["selected_runs"],
        time_for_lights_turn_on=3.0,
    )

    # At 1017.25 Hz (0.00098304 s per sample), sample 1018 is the first after 1 s and
    # sample 5087 the first after 5 s.
    assert _first_kept_sample(default_run) == 1018
    assert _first_kept_sample(long_drop_run) == 5087
    assert _saved_time_for_lights_turn_on(default_run) == 1.0
    assert _saved_time_for_lights_turn_on(long_drop_run) == 5.0


def test_step3_on_one_run_name_applies_the_form_and_updates_its_set(prototyped_sessions):
    default_run = prototyped_sessions["default_run"]
    session_a = prototyped_sessions["sessions"][0]

    step3(
        base_dir=prototyped_sessions["base_dir"],
        selected_folders=[session_a],
        selected_runs={session_a: ["default"]},
        time_for_lights_turn_on=3.0,
    )

    # Sample 3052 is the first after 3 s.
    assert _first_kept_sample(default_run) == 3052
    parameter_set_path = default_run.parents[1] / "parameter_sets" / "default.json"
    with parameter_set_path.open() as parameters_file:
        assert json.load(parameters_file)["timeForLightsTurnOn"] == 3.0


def test_step4_computes_each_run_name_with_its_own_parameter_set(prototyped_sessions):
    session_a, session_b = prototyped_sessions["sessions"]
    default_run = prototyped_sessions["default_run"]
    long_drop_run = prototyped_sessions["long_drop_run"]
    base_dir = prototyped_sessions["base_dir"]
    step4(base_dir=base_dir, selected_folders=[session_a], selected_runs={session_a: ["default"]})
    step4(
        base_dir=base_dir,
        selected_folders=[session_b],
        selected_runs={session_b: ["long_drop"]},
        time_for_lights_turn_on=5.0,
        compute_binned_metrics=True,
        binned_metrics_width=60,
    )
    (long_drop_run / "binned_metrics_region.csv").unlink()

    # The form leaves binned metrics off, as only the default set does.
    step4(
        base_dir=base_dir,
        selected_folders=prototyped_sessions["sessions"],
        selected_runs=prototyped_sessions["selected_runs"],
        compute_binned_metrics=False,
    )

    assert not (default_run / "binned_metrics_region.csv").exists()
    assert (long_drop_run / "binned_metrics_region.csv").exists()
    with (long_drop_run / "GuPPyParamtersUsed.json").open() as parameters_file:
        assert json.load(parameters_file)["binnedMetricsWidth"] == 60
