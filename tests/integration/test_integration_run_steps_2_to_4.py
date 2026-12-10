import json
import shutil
from pathlib import Path

import pytest

from guppy.orchestration.run_through import RunStepsFailureError
from guppy.testing.api import (
    assign_parameters,
    label_groups,
    locate_run_folder,
    run_steps_2_to_4,
    step1,
)
from guppy.utils.completed_steps import read_completed_steps, read_group_completed_steps
from guppy_test_data import STUBBED_TESTING_DATA

from .integration_helpers import REPRESENTATIVE_SESSIONS


def _saved_parameter(*, run_folder: str, key: str) -> object:
    with (Path(run_folder) / "GuPPyParamtersUsed.json").open() as parameters_file:
        return json.load(parameters_file)[key]


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    """Two sessions whose runs were assigned a 1 s and a 3 s initial drop, run together in assigned mode."""
    base_dir = tmp_path_factory.mktemp("run_steps_2_to_4")
    config = REPRESENTATIVE_SESSIONS["csv"]
    sessions = {}
    for session_name, run_name in (("session_a", "default"), ("session_b", "long_drop")):
        session = base_dir / session_name
        shutil.copytree(Path(str(STUBBED_TESTING_DATA)) / config["session_subdir"], session)
        step1(
            base_dir=str(base_dir),
            selected_folders=[str(session)],
            store_id_to_store_label=config["store_id_to_store_label"],
            run_name=run_name,
        )
        sessions[str(session)] = run_name

    for session, run_name in sessions.items():
        assign_parameters(
            base_dir=str(base_dir),
            selected_folders=[session],
            selected_runs={session: [run_name]},
            parameters={"timeForLightsTurnOn": 3.0 if run_name == "long_drop" else 1.0},
        )

    selected_runs = {session: [run_name] for session, run_name in sessions.items()}
    run_steps_2_to_4(
        base_dir=str(base_dir),
        selected_folders=list(sessions),
        selected_runs=selected_runs,
        parameter_mode="assigned",
    )
    return {
        "base_dir": str(base_dir),
        "selected_runs": selected_runs,
        "run_folders": [locate_run_folder(session=session) for session in sessions],
    }


class TestRunSteps2To4:
    def test_every_run_completes_steps_2_to_4_in_order(self, experiment):
        for run_folder in experiment["run_folders"]:
            completed_steps = read_completed_steps(folder=run_folder)
            assert (
                completed_steps["read_raw_data"] < completed_steps["preprocess"] < completed_steps["psth"]
            ), run_folder

    def test_each_run_runs_with_its_assigned_parameters(self, experiment):
        default_run_folder, long_drop_run_folder = experiment["run_folders"]

        assert _saved_parameter(run_folder=default_run_folder, key="timeForLightsTurnOn") == 1.0
        assert _saved_parameter(run_folder=long_drop_run_folder, key="timeForLightsTurnOn") == 3.0

    def test_group_analysis_runs_last_on_the_selected_groups(self, experiment, tmp_path):
        label_groups(
            member_run_folders=experiment["run_folders"], destination_directory=str(tmp_path), group_name="all"
        )
        group_folder = str(tmp_path / "all_group")

        run_steps_2_to_4(
            base_dir=experiment["base_dir"],
            selected_folders=list(experiment["selected_runs"]),
            selected_runs=experiment["selected_runs"],
            selected_group_folders=[group_folder],
            parameter_mode="assigned",
        )

        group_finished = read_group_completed_steps(group_folder=group_folder)["group_analysis"]
        last_psth = max(read_completed_steps(folder=folder)["psth"] for folder in experiment["run_folders"])
        assert group_finished > last_psth


class TestRunSteps2To4AfterASessionFails:
    @pytest.fixture
    def labelled_sessions(self, tmp_path):
        """Two copies of the stubbed CSV session labelled under run "default"; session_a's control channel is gone."""
        config = REPRESENTATIVE_SESSIONS["csv"]
        sessions = []
        for session_name in ("session_a", "session_b"):
            session = tmp_path / session_name
            shutil.copytree(Path(str(STUBBED_TESTING_DATA)) / config["session_subdir"], session)
            sessions.append(str(session))
        step1(
            base_dir=str(tmp_path),
            selected_folders=sessions,
            store_id_to_store_label=config["store_id_to_store_label"],
            run_name="default",
        )
        (tmp_path / "session_a" / "Sample_Control_Channel.csv").unlink()
        return {"base_dir": str(tmp_path), "sessions": sessions}

    def test_the_other_sessions_finish_every_step(self, labelled_sessions, tmp_path):
        session_a, session_b = labelled_sessions["sessions"]

        with pytest.raises(RunStepsFailureError) as exception_info:
            run_steps_2_to_4(
                base_dir=labelled_sessions["base_dir"],
                selected_folders=labelled_sessions["sessions"],
                selected_runs={session_a: ["default"], session_b: ["default"]},
                selected_group_folders=[str(tmp_path / "all_group")],
            )

        assert str(exception_info.value).startswith(
            "Run Steps 2–4: 1 of 2 session(s) failed a step. Group Analysis was skipped.\n"
            "Read Raw Data failed for 1 of 2 session(s). The other 1 finished.\n"
            "[session_a] "
        )
        completed_a = read_completed_steps(folder=locate_run_folder(session=session_a))
        completed_b = read_completed_steps(folder=locate_run_folder(session=session_b))
        assert sorted(set(completed_a) & {"read_raw_data", "preprocess", "psth"}) == []
        assert sorted(set(completed_b) & {"read_raw_data", "preprocess", "psth"}) == [
            "preprocess",
            "psth",
            "read_raw_data",
        ]
