import json

import pytest

from guppy.orchestration.parameter_sets import (
    parameter_set_path,
    read_parameter_set,
    selected_run_names,
    split_by_parameter_set,
    write_parameter_set,
)


@pytest.fixture
def output_root_folder(tmp_path):
    folder = tmp_path / "output_root"
    folder.mkdir()
    return str(folder)


@pytest.fixture
def input_parameters(output_root_folder):
    # Four sessions: two on run name "default", one on "long_drop", one on "no_control".
    return {
        "output_root_folder": output_root_folder,
        "session_folders": ["/data/s1", "/data/s2", "/data/s3", "/data/s4"],
        "selected_runs": {
            "/data/s1": ["default"],
            "/data/s2": ["long_drop"],
            "/data/s3": ["default"],
            "/data/s4": ["no_control"],
        },
        "timeForLightsTurnOn": 1,
        "isosbestic_control": True,
        "numberOfCores": 2,
    }


class TestParameterSetFiles:
    def test_path_is_under_the_output_root(self, output_root_folder):
        path = parameter_set_path(output_root_folder=output_root_folder, run_name="long_drop")
        assert str(path) == f"{output_root_folder}/parameter_sets/long_drop.json"

    def test_read_returns_none_when_no_set_is_saved(self, output_root_folder):
        assert read_parameter_set(output_root_folder=output_root_folder, run_name="default") is None

    def test_write_then_read_drops_the_artifact_keys(self, output_root_folder):
        write_parameter_set(
            output_root_folder=output_root_folder,
            run_name="default",
            analysis_parameters={
                "timeForLightsTurnOn": 5,
                "removeArtifacts": True,
                "artifactsRemovalMethod": "concatenate",
            },
        )
        assert read_parameter_set(output_root_folder=output_root_folder, run_name="default") == {
            "timeForLightsTurnOn": 5
        }


class TestSelectedRunNames:
    def test_each_name_once_in_selection_order(self, input_parameters):
        assert selected_run_names(inputParameters=input_parameters) == ["default", "long_drop", "no_control"]


class TestSplitByParameterSet:
    def test_no_saved_sets_returns_the_input_unchanged(self, input_parameters):
        assert split_by_parameter_set(inputParameters=input_parameters) == [input_parameters]

    def test_one_saved_set_lets_the_form_apply_to_every_run(self, input_parameters, output_root_folder):
        write_parameter_set(
            output_root_folder=output_root_folder, run_name="long_drop", analysis_parameters={"timeForLightsTurnOn": 5}
        )
        assert split_by_parameter_set(inputParameters=input_parameters) == [input_parameters]

    def test_several_saved_sets_give_one_input_per_run_name(self, input_parameters, output_root_folder):
        write_parameter_set(
            output_root_folder=output_root_folder, run_name="default", analysis_parameters={"timeForLightsTurnOn": 2}
        )
        write_parameter_set(
            output_root_folder=output_root_folder,
            run_name="long_drop",
            analysis_parameters={"timeForLightsTurnOn": 5, "isosbestic_control": False},
        )

        split = split_by_parameter_set(inputParameters=input_parameters)

        assert split == [
            {
                **input_parameters,
                "session_folders": ["/data/s1", "/data/s3"],
                "selected_runs": {"/data/s1": ["default"], "/data/s3": ["default"]},
                "timeForLightsTurnOn": 2,
            },
            {
                **input_parameters,
                "session_folders": ["/data/s2"],
                "selected_runs": {"/data/s2": ["long_drop"]},
                "timeForLightsTurnOn": 5,
                "isosbestic_control": False,
            },
            # No saved set for "no_control", so it keeps the form's values.
            {
                **input_parameters,
                "session_folders": ["/data/s4"],
                "selected_runs": {"/data/s4": ["no_control"]},
            },
        ]

    def test_a_session_with_two_runs_appears_under_each_run_name(self, input_parameters, output_root_folder):
        input_parameters["session_folders"] = ["/data/s1"]
        input_parameters["selected_runs"] = {"/data/s1": ["default", "long_drop"]}
        write_parameter_set(
            output_root_folder=output_root_folder, run_name="default", analysis_parameters={"timeForLightsTurnOn": 2}
        )
        write_parameter_set(
            output_root_folder=output_root_folder, run_name="long_drop", analysis_parameters={"timeForLightsTurnOn": 5}
        )

        split = split_by_parameter_set(inputParameters=input_parameters)

        assert [(entry["selected_runs"], entry["timeForLightsTurnOn"]) for entry in split] == [
            ({"/data/s1": ["default"]}, 2),
            ({"/data/s1": ["long_drop"]}, 5),
        ]


def test_written_file_is_readable_json(output_root_folder):
    write_parameter_set(
        output_root_folder=output_root_folder, run_name="default", analysis_parameters={"nSecPrev": -10}
    )
    with parameter_set_path(output_root_folder=output_root_folder, run_name="default").open() as parameters_file:
        assert json.load(parameters_file) == {"nSecPrev": -10}
