import pytest

from guppy.orchestration.assigned_parameters import ASSIGNED_MODE
from guppy.orchestration.run_through import (
    artifact_removal_parameters,
    run_steps_2_to_4,
)
from guppy.orchestration.save_parameters import (
    build_analysis_parameters,
    write_analysis_parameters,
)
from guppy.utils.completed_steps import read_completed_steps


@pytest.fixture
def input_parameters(base_input_parameters, tmp_path):
    """Two sessions: session_a has run "default"; session_b has runs "default" and "long_drop"."""
    run_folders = {
        "session_a": ["default"],
        "session_b": ["default", "long_drop"],
    }
    for session, run_names in run_folders.items():
        for run_name in run_names:
            run_folder = tmp_path / session / f"output_{run_name}"
            run_folder.mkdir(parents=True)
            (run_folder / "storesList.csv").write_text("Sample_Signal_Channel\nsignal_region\n")
    session_a = str(tmp_path / "session_a")
    session_b = str(tmp_path / "session_b")
    return {
        **base_input_parameters,
        "session_folders": [session_a, session_b],
        "selected_runs": {session_a: ["default"], session_b: ["default", "long_drop"]},
        "selected_group_folders": [],
        # The form's PSTH window starts before the event; the shared fixture's does not.
        "nSecPrev": -5.0,
    }


class TestArtifactRemovalParameters:
    def test_none_when_no_run_recorded_artifact_removal(self, input_parameters):
        assert artifact_removal_parameters(input_parameters=input_parameters) is None

    def test_narrowed_to_the_runs_that_recorded_it(self, input_parameters, tmp_path):
        write_analysis_parameters(
            destination=str(tmp_path / "session_b" / "output_long_drop"),
            analysis_parameters=build_analysis_parameters(inputParameters=input_parameters),
            remove_artifacts=True,
        )

        narrowed = artifact_removal_parameters(input_parameters=input_parameters)

        session_b = str(tmp_path / "session_b")
        assert (narrowed["session_folders"], narrowed["selected_runs"]) == ([session_b], {session_b: ["long_drop"]})


class TestRunSteps2To4:
    def test_invalid_psth_window_stops_before_any_step_runs(self, input_parameters, tmp_path):
        with pytest.raises(ValueError, match="baselineCorrectionStart=-20"):
            run_steps_2_to_4({**input_parameters, "baselineCorrectionStart": -20.0})

        assert read_completed_steps(folder=str(tmp_path / "session_a" / "output_default")) == {}

    def test_unassigned_run_stops_before_any_step_runs(self, input_parameters, tmp_path):
        with pytest.raises(ValueError, match="these runs have no parameters assigned"):
            run_steps_2_to_4({**input_parameters, "parameter_mode": ASSIGNED_MODE})

        assert read_completed_steps(folder=str(tmp_path / "session_a" / "output_default")) == {}
