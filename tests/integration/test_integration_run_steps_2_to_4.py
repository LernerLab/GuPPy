import json
import shutil
from pathlib import Path

import pytest

from guppy.testing.api import (
    label_groups,
    locate_run_folder,
    run_steps_2_to_4,
    step1,
    step2,
    step3,
)
from guppy.utils.completed_steps import read_completed_steps, read_group_completed_steps
from guppy_test_data import STUBBED_TESTING_DATA

from .integration_helpers import REPRESENTATIVE_SESSIONS


def _saved_parameter(*, run_folder: str, key: str) -> object:
    with (Path(run_folder) / "GuPPyParamtersUsed.json").open() as parameters_file:
        return json.load(parameters_file)[key]


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    """Two sessions under different run names; "long_drop" was prototyped with a longer initial drop."""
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

    prototype = str(base_dir / "session_b")
    step2(base_dir=str(base_dir), selected_folders=[prototype], selected_runs={prototype: ["long_drop"]})
    step3(
        base_dir=str(base_dir),
        selected_folders=[prototype],
        selected_runs={prototype: ["long_drop"]},
        time_for_lights_turn_on=3.0,
    )

    selected_runs = {session: [run_name] for session, run_name in sessions.items()}
    run_steps_2_to_4(base_dir=str(base_dir), selected_folders=list(sessions), selected_runs=selected_runs)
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

    def test_each_run_name_runs_with_its_own_parameters(self, experiment):
        default_run_folder, long_drop_run_folder = experiment["run_folders"]

        # "default" was never prototyped, so it ran with the form's default of 1 s.
        assert _saved_parameter(run_folder=default_run_folder, key="timeForLightsTurnOn") == 1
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
        )

        group_finished = read_group_completed_steps(group_folder=group_folder)["group_analysis"]
        last_psth = max(read_completed_steps(folder=folder)["psth"] for folder in experiment["run_folders"])
        assert group_finished > last_psth
