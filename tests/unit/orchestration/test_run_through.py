import pytest

from guppy.orchestration.assigned_parameters import ASSIGNED_MODE
from guppy.orchestration.run_through import (
    RunStepsFailureError,
    artifact_removal_parameters,
    run_steps_2_to_4,
)
from guppy.orchestration.save_parameters import (
    build_analysis_parameters,
    write_analysis_parameters,
)
from guppy.utils.completed_steps import read_completed_steps
from guppy.utils.session_failures import SessionFailureError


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
        "compare_by": [],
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


class TestRunSteps2To4WithAColumnChosen:
    """The steps themselves are replaced, since what is under test is which steps the button runs."""

    def test_runs_only_steps_2_to_4(self, input_parameters, monkeypatch, tmp_path):
        calls = []
        for step_title, function_name in (
            ("Read Raw Data", "run_read_raw_data_step"),
            ("Preprocess", "run_preprocess_step"),
            ("PSTH Computation", "run_psth_step"),
        ):
            monkeypatch.setattr(
                f"guppy.orchestration.run_through.{function_name}",
                lambda params, step_title=step_title: calls.append(step_title),
            )

        run_steps_2_to_4({**input_parameters, "compare_by": ["treatment"]})

        assert calls == ["Read Raw Data", "Preprocess", "PSTH Computation"]


class TestRunSteps2To4AfterFailures:
    """The steps themselves are replaced, since what is under test is how the run reacts to their failures."""

    @pytest.fixture
    def calls(self, monkeypatch, tmp_path):
        session_a = str(tmp_path / "session_a")
        calls = []

        def read_raw_data(params):
            calls.append(("Read Raw Data", params["session_folders"]))
            raise SessionFailureError(
                step_name="Read Raw Data",
                session_count=2,
                failures={"session_a": FileNotFoundError("Sample_Control_Channel.csv")},
                failed_session_folders=[session_a],
            )

        def preprocess(params):
            calls.append(("Preprocess", params["session_folders"]))
            raise ValueError("timeForLightsTurnOn=500 is past the end of the signal")

        def psth(params):
            calls.append(("PSTH Computation", params["session_folders"]))

        monkeypatch.setattr("guppy.orchestration.run_through.run_read_raw_data_step", read_raw_data)
        monkeypatch.setattr("guppy.orchestration.run_through.run_preprocess_step", preprocess)
        monkeypatch.setattr("guppy.orchestration.run_through.run_psth_step", psth)
        return calls

    @pytest.fixture
    def two_sessions(self, input_parameters, tmp_path):
        session_a = str(tmp_path / "session_a")
        session_b = str(tmp_path / "session_b")
        return {
            **input_parameters,
            "selected_runs": {session_a: ["default"], session_b: ["default"]},
        }

    def test_failed_sessions_are_left_out_of_later_steps(self, two_sessions, calls, tmp_path):
        with pytest.raises(RunStepsFailureError):
            run_steps_2_to_4(two_sessions)

        session_a = str(tmp_path / "session_a")
        session_b = str(tmp_path / "session_b")
        # session_b alone reaches Preprocess, fails there, and leaves nothing for PSTH.
        assert calls == [("Read Raw Data", [session_a, session_b]), ("Preprocess", [session_b])]

    def test_error_names_every_step_that_failed(self, two_sessions, calls):
        with pytest.raises(RunStepsFailureError) as exception_info:
            run_steps_2_to_4(two_sessions)

        assert str(exception_info.value) == (
            "Run Steps 2–4: 2 of 2 session(s) failed a step.\n"
            "Read Raw Data failed for 1 of 2 session(s). The other 1 finished.\n"
            "[session_a] FileNotFoundError: Sample_Control_Channel.csv\n"
            "Preprocess failed for [session_b]: ValueError: timeForLightsTurnOn=500 is past the end of the signal"
        )
