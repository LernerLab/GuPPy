import json
from pathlib import Path

import pytest

from guppy.orchestration.run_through import plan_run_through
from guppy.orchestration.save_parameters import (
    build_analysis_parameters,
    write_analysis_parameters,
)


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
        # The form's PSTH window starts before the event; the shared fixture's does not.
        "nSecPrev": -5.0,
    }


def _save_snapshot(*, run_folder: Path, input_parameters: dict, remove_artifacts: bool | None = None, **changes):
    write_analysis_parameters(
        destination=str(run_folder),
        analysis_parameters=build_analysis_parameters(inputParameters={**input_parameters, **changes}),
        remove_artifacts=remove_artifacts,
    )


class TestPlanRunThrough:
    def test_one_batch_per_run_name_in_selection_order(self, input_parameters, tmp_path):
        batches = plan_run_through(input_parameters=input_parameters)

        session_a = str(tmp_path / "session_a")
        session_b = str(tmp_path / "session_b")
        assert [batch.run_name for batch in batches] == ["default", "long_drop"]
        assert batches[0].input_parameters["session_folders"] == [session_a, session_b]
        assert batches[0].input_parameters["selected_runs"] == {session_a: ["default"], session_b: ["default"]}
        assert batches[1].input_parameters["session_folders"] == [session_b]
        assert batches[1].input_parameters["selected_runs"] == {session_b: ["long_drop"]}

    def test_run_name_without_saved_parameters_takes_the_form(self, input_parameters):
        batches = plan_run_through(input_parameters=input_parameters)

        assert [batch.input_parameters["timeForLightsTurnOn"] for batch in batches] == [5.0, 5.0]

    def test_saved_parameters_apply_to_every_run_of_that_name(self, input_parameters, tmp_path):
        _save_snapshot(
            run_folder=tmp_path / "session_b" / "output_long_drop",
            input_parameters=input_parameters,
            timeForLightsTurnOn=30.0,
            numberOfCores=8,
        )
        _save_snapshot(
            run_folder=tmp_path / "session_a" / "output_default",
            input_parameters=input_parameters,
            isosbestic_control=False,
        )

        default, long_drop = plan_run_through(input_parameters=input_parameters)

        # session_b's "default" run has no snapshot and runs with session_a's.
        assert (default.input_parameters["timeForLightsTurnOn"], default.input_parameters["isosbestic_control"]) == (
            5.0,
            False,
        )
        assert (
            long_drop.input_parameters["timeForLightsTurnOn"],
            long_drop.input_parameters["isosbestic_control"],
        ) == (
            30.0,
            True,
        )
        # The number of cores is not an analysis parameter and stays the form's.
        assert long_drop.input_parameters["numberOfCores"] == 1

    def test_disagreeing_saved_parameters_within_a_run_name_raise(self, input_parameters, tmp_path):
        _save_snapshot(
            run_folder=tmp_path / "session_a" / "output_default", input_parameters=input_parameters, nSecPost=10.0
        )
        _save_snapshot(
            run_folder=tmp_path / "session_b" / "output_default", input_parameters=input_parameters, nSecPost=20.0
        )

        with pytest.raises(ValueError, match="The runs named 'default' saved different parameters"):
            plan_run_through(input_parameters=input_parameters)

    def test_saved_parameters_are_validated_before_anything_runs(self, input_parameters, tmp_path):
        _save_snapshot(
            run_folder=tmp_path / "session_b" / "output_long_drop",
            input_parameters=input_parameters,
            baselineCorrectionStart=-20.0,
        )

        with pytest.raises(ValueError, match="baselineCorrectionStart"):
            plan_run_through(input_parameters=input_parameters)

    def test_runs_that_recorded_artifact_removal_are_listed(self, input_parameters, tmp_path):
        _save_snapshot(
            run_folder=tmp_path / "session_b" / "output_default",
            input_parameters=input_parameters,
            remove_artifacts=True,
        )

        default, long_drop = plan_run_through(input_parameters=input_parameters)

        assert default.artifact_session_folders == [str(tmp_path / "session_b")]
        assert long_drop.artifact_session_folders == []

    def test_older_snapshot_missing_a_key_keeps_the_form_value(self, input_parameters, tmp_path):
        run_folder = tmp_path / "session_b" / "output_long_drop"
        _save_snapshot(run_folder=run_folder, input_parameters=input_parameters, timeForLightsTurnOn=30.0)
        snapshot_path = run_folder / "GuPPyParamtersUsed.json"
        snapshot = json.loads(snapshot_path.read_text())
        del snapshot["binnedMetricsWidth"]
        snapshot_path.write_text(json.dumps(snapshot))

        _, long_drop = plan_run_through(input_parameters={**input_parameters, "binnedMetricsWidth": 60})

        assert (
            long_drop.input_parameters["timeForLightsTurnOn"],
            long_drop.input_parameters["binnedMetricsWidth"],
        ) == (
            30.0,
            60,
        )
