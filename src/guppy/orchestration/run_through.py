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
from ..utils.session_failures import SessionFailureError
from ..utils.utils import parse_run_name, relative_output_labels, select_run_folders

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


class RunStepsFailureError(Exception):
    """Raised at the end of Run Steps 2–4 when one or more sessions failed a step."""


def _restrict_to_sessions(*, input_parameters: dict[str, object], session_folders: list[str]) -> dict[str, object]:
    kept = [session for session in input_parameters["session_folders"] if session in session_folders]
    return {
        **input_parameters,
        "session_folders": kept,
        "selected_runs": {session: input_parameters["selected_runs"][session] for session in kept},
    }


@step_error_handler
def run_steps_2_to_4(input_parameters: dict[str, object]) -> None:
    """Run Read Raw Data, Preprocess, and PSTH Computation on every selected run, then Group Analysis.

    Each step runs on every selected run before the next step starts, with the parameters the
    Parameter Selection card's mode gives each run. Runs that recorded Remove Artifacts have their
    artifacts removed again after Preprocess. A session that fails a step is left out of the steps
    after it, and the others carry on. Group Analysis runs last, grouping the sessions by the
    chosen Compare By column, when a column is chosen and no session failed.

    Parameters
    ----------
    input_parameters : dict
        Full pipeline input parameters from the homepage form.

    Raises
    ------
    RunStepsFailureError
        After the last step, when any session failed a step, naming each step's failed sessions.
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
    run_group_analysis = bool(input_parameters["compare_by"])
    stage_count = len(stages) + int(run_group_analysis)

    session_folders = list(input_parameters["session_folders"])
    labels = relative_output_labels(session_folders)
    remaining = list(session_folders)
    failure_reports = []
    for index, (step_title, run_step, stage_parameters) in enumerate(stages, start=1):
        stage_parameters = _restrict_to_sessions(input_parameters=stage_parameters, session_folders=remaining)
        stage_sessions = stage_parameters["session_folders"]
        if not stage_sessions:
            continue
        progress.set_stage(f"{step_title} ({index} of {stage_count})")
        logger.info("Run Steps 2-4: %s", step_title)
        # The steps keep going past a failing session and name the failures when they finish;
        # anything else a step raises fails every session it ran on.
        try:
            run_step(stage_parameters)
        except SessionFailureError as error:
            failed = error.failed_session_folders
            failure_reports.append(str(error))
        except Exception as error:
            logger.exception("Run Steps 2-4: %s failed", step_title)
            failed = stage_sessions
            named = ", ".join(labels[session] for session in failed)
            failure_reports.append(f"{step_title} failed for [{named}]: {type(error).__name__}: {error}")
        else:
            failed = []
        remaining = [session for session in remaining if session not in failed]

    if failure_reports:
        progress.set_stage(None)
        failed_count = len(session_folders) - len(remaining)
        summary = f"Run Steps 2–4: {failed_count} of {len(session_folders)} session(s) failed a step."
        if run_group_analysis:
            summary += " Group Analysis was skipped."
        raise RunStepsFailureError("\n".join([summary, *failure_reports]))
    if run_group_analysis:
        progress.set_stage(f"Group Analysis ({stage_count} of {stage_count})")
        run_group_analysis_step(input_parameters)
