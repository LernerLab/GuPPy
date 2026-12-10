import json
from pathlib import Path

import pytest

from guppy.orchestration.assigned_parameters import (
    ASSIGNED_PARAMETERS_FILENAME,
    assign_parameters,
    read_assigned_parameters,
    split_by_assigned_parameters,
    unassign_parameters,
)


def _make_run_folder(session: Path, run_name: str) -> Path:
    run_folder = session / f"output_{run_name}"
    run_folder.mkdir()
    # storesList.csv must exist so select_run_folders accepts the run name.
    (run_folder / "storesList.csv").touch()
    return run_folder


def _write_assigned(run_folder: Path, parameters: dict[str, object]) -> None:
    (run_folder / ASSIGNED_PARAMETERS_FILENAME).write_text(json.dumps(parameters))


@pytest.fixture
def sessions(tmp_path):
    """Two sessions under one root: ``session_a`` with runs ``default`` and ``long_drop``, ``session_b`` with ``default``."""
    session_a = tmp_path / "session_a"
    session_b = tmp_path / "session_b"
    session_a.mkdir()
    session_b.mkdir()
    return {
        "session_a": session_a,
        "session_b": session_b,
        "a_default": _make_run_folder(session_a, "default"),
        "a_long_drop": _make_run_folder(session_a, "long_drop"),
        "b_default": _make_run_folder(session_b, "default"),
    }


@pytest.fixture
def input_parameters(tmp_path, sessions):
    """Inputs selecting every run of both sessions, in assigned mode."""
    return {
        "input_root_folder": str(tmp_path),
        "output_root_folder": str(tmp_path),
        "session_folders": [str(sessions["session_a"]), str(sessions["session_b"])],
        "selected_runs": {
            str(sessions["session_a"]): ["default", "long_drop"],
            str(sessions["session_b"]): ["default"],
        },
        "parameter_mode": "assigned",
        "timeForLightsTurnOn": 3.0,
        "combine_data": False,
    }


class TestAssignAndUnassign:
    def test_assign_writes_every_selected_run_without_recorded_keys(self, sessions, input_parameters):
        analysis_parameters = {
            "guppy_version": "1.0",
            "timeForLightsTurnOn": 3.0,
            "removeArtifacts": None,
            "artifactsRemovalMethod": None,
        }

        run_folders = assign_parameters(inputParameters=input_parameters, analysis_parameters=analysis_parameters)

        assert sorted(run_folders) == sorted(str(sessions[key]) for key in ("a_default", "a_long_drop", "b_default"))
        assert read_assigned_parameters(run_folder=str(sessions["a_long_drop"])) == {"timeForLightsTurnOn": 3.0}

    def test_assign_skips_unselected_runs(self, sessions, input_parameters):
        input_parameters["selected_runs"] = {
            str(sessions["session_a"]): ["default"],
            str(sessions["session_b"]): ["default"],
        }

        assign_parameters(inputParameters=input_parameters, analysis_parameters={"timeForLightsTurnOn": 3.0})

        assert read_assigned_parameters(run_folder=str(sessions["a_default"])) == {"timeForLightsTurnOn": 3.0}
        assert read_assigned_parameters(run_folder=str(sessions["a_long_drop"])) is None

    def test_unassign_removes_the_file_from_selected_runs(self, sessions, input_parameters):
        _write_assigned(sessions["a_default"], {"timeForLightsTurnOn": 1.0})
        _write_assigned(sessions["b_default"], {"timeForLightsTurnOn": 1.0})
        input_parameters["session_folders"] = [str(sessions["session_a"])]
        input_parameters["selected_runs"] = {str(sessions["session_a"]): ["default"]}

        unassign_parameters(inputParameters=input_parameters)

        assert read_assigned_parameters(run_folder=str(sessions["a_default"])) is None
        assert read_assigned_parameters(run_folder=str(sessions["b_default"])) == {"timeForLightsTurnOn": 1.0}


class TestSplitByAssignedParameters:
    def test_live_mode_returns_inputs_unchanged(self, sessions, input_parameters):
        input_parameters["parameter_mode"] = "live"
        _write_assigned(sessions["a_default"], {"timeForLightsTurnOn": 1.0, "combine_data": False})

        assert split_by_assigned_parameters(inputParameters=input_parameters) == [input_parameters]

    def test_assign_mode_refuses_to_run(self, input_parameters):
        input_parameters["parameter_mode"] = "assign"

        with pytest.raises(ValueError, match="Steps do not run"):
            split_by_assigned_parameters(inputParameters=input_parameters)

    def test_missing_mode_counts_as_live(self, input_parameters):
        del input_parameters["parameter_mode"]

        assert split_by_assigned_parameters(inputParameters=input_parameters) == [input_parameters]

    def test_groups_runs_by_their_assigned_parameters(self, sessions, input_parameters):
        _write_assigned(sessions["a_default"], {"timeForLightsTurnOn": 1.0, "combine_data": False})
        _write_assigned(sessions["a_long_drop"], {"timeForLightsTurnOn": 5.0, "combine_data": False})
        _write_assigned(sessions["b_default"], {"timeForLightsTurnOn": 1.0, "combine_data": False})

        split = split_by_assigned_parameters(inputParameters=input_parameters)

        session_a = str(sessions["session_a"])
        session_b = str(sessions["session_b"])
        assert [inputs["timeForLightsTurnOn"] for inputs in split] == [1.0, 5.0]
        assert split[0]["selected_runs"] == {session_a: ["default"], session_b: ["default"]}
        assert split[0]["session_folders"] == [session_a, session_b]
        assert split[1]["selected_runs"] == {session_a: ["long_drop"]}
        assert split[1]["session_folders"] == [session_a]

    def test_unassigned_runs_raise_naming_each(self, sessions, input_parameters):
        _write_assigned(sessions["a_default"], {"timeForLightsTurnOn": 1.0, "combine_data": False})

        with pytest.raises(ValueError, match="have no parameters assigned") as error:
            split_by_assigned_parameters(inputParameters=input_parameters)

        assert str(sessions["a_long_drop"]) in str(error.value)
        assert str(sessions["b_default"]) in str(error.value)
        assert str(sessions["a_default"]) not in str(error.value)

    def test_combine_data_over_differently_assigned_same_name_runs_raises(self, sessions, input_parameters):
        input_parameters["selected_runs"] = {
            str(sessions["session_a"]): ["default"],
            str(sessions["session_b"]): ["default"],
        }
        _write_assigned(sessions["a_default"], {"timeForLightsTurnOn": 1.0, "combine_data": True})
        _write_assigned(sessions["b_default"], {"timeForLightsTurnOn": 5.0, "combine_data": True})

        with pytest.raises(ValueError, match="run name 'default'"):
            split_by_assigned_parameters(inputParameters=input_parameters)

    def test_combine_data_over_identically_assigned_runs_is_one_group(self, sessions, input_parameters):
        input_parameters["selected_runs"] = {
            str(sessions["session_a"]): ["default"],
            str(sessions["session_b"]): ["default"],
        }
        _write_assigned(sessions["a_default"], {"timeForLightsTurnOn": 1.0, "combine_data": True})
        _write_assigned(sessions["b_default"], {"timeForLightsTurnOn": 1.0, "combine_data": True})

        split = split_by_assigned_parameters(inputParameters=input_parameters)

        assert len(split) == 1
        assert split[0]["combine_data"] is True
