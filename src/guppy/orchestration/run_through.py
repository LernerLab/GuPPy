import logging
from collections.abc import Callable

from .assigned_parameters import split_by_assigned_parameters
from .group_analysis import run_group_analysis_step
from .preprocess import run_preprocess_step, run_remove_artifacts_step
from .psth import (
    _validate_psth_significance_parameters,
    _validate_psth_window_parameters,
    run_psth_step,
)
from .read_raw_data import run_read_raw_data_step
from .save_parameters import read_artifact_provenance
from ..utils import progress
from ..utils.progress import step_error_handler
from ..utils.utils import parse_run_name, select_run_folders

logger = logging.getLogger(__name__)


def artifact_removal_parameters(*, input_parameters: dict[str, object]) -> dict[str, object] | None:
    """Restrict the input parameters to the selected runs that recorded Remove Artifacts.

    Parameters
    ----------
    input_parameters : dict
        Full pipeline input parameters from the homepage form.

    Returns
    -------
    dict or None
        The input parameters with ``session_folders`` and ``selected_runs`` narrowed to those runs,
        or None when no selected run recorded Remove Artifacts.
    """
    selected_runs = {}
    for session in input_parameters["session_folders"]:
        run_names = [
            parse_run_name(run_folder)
            for run_folder in select_run_folders(session, inputParameters=input_parameters)
            if read_artifact_provenance(destination=run_folder)[0]
        ]
        if run_names:
            selected_runs[session] = run_names
    if not selected_runs:
        return None
    return {
        **input_parameters,
        "session_folders": [session for session in input_parameters["session_folders"] if session in selected_runs],
        "selected_runs": selected_runs,
    }


@step_error_handler
def run_steps_2_to_4(input_parameters: dict[str, object]) -> None:
    """Run Read Raw Data, Preprocess, and PSTH Computation on every selected run, then Group Analysis.

    Each step runs on every selected run before the next step starts, with the parameters the
    Parameter Selection card's mode gives each run. Runs that recorded Remove Artifacts have their
    artifacts removed again after Preprocess. Group Analysis runs last, on the selected groups,
    when any are selected.

    Parameters
    ----------
    input_parameters : dict
        Full pipeline input parameters from the homepage form.
    """
    # Checked for every parameter set before anything runs, so a bad PSTH window does not
    # surface only after Steps 2 and 3 have run on every session.
    for parameter_set_inputs in split_by_assigned_parameters(inputParameters=input_parameters):
        _validate_psth_window_parameters(parameter_set_inputs)
        _validate_psth_significance_parameters(parameter_set_inputs)
    # Read before Preprocess, which resets each run's recorded artifact removal.
    artifact_parameters = artifact_removal_parameters(input_parameters=input_parameters)

    stages: list[tuple[str, Callable[[dict[str, object]], None], dict[str, object]]] = [
        ("Read Raw Data", run_read_raw_data_step, input_parameters),
        ("Preprocess", run_preprocess_step, input_parameters),
    ]
    if artifact_parameters is not None:
        stages.append(("Remove Artifacts", run_remove_artifacts_step, artifact_parameters))
    stages.append(("PSTH Computation", run_psth_step, input_parameters))
    if input_parameters["selected_group_folders"]:
        stages.append(("Group Analysis", run_group_analysis_step, input_parameters))

    for index, (step_title, run_step, stage_parameters) in enumerate(stages, start=1):
        progress.set_stage(f"{step_title} ({index} of {len(stages)})")
        logger.info("Run Steps 2-4: %s", step_title)
        run_step(stage_parameters)
