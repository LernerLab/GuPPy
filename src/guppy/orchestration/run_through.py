import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .group_analysis import run_group_analysis_step
from .preprocess import run_preprocess_step, run_remove_artifacts_step
from .psth import (
    _validate_psth_significance_parameters,
    _validate_psth_window_parameters,
    run_psth_step,
)
from .read_raw_data import run_read_raw_data_step
from .save_parameters import build_analysis_parameters, read_artifact_provenance
from ..utils import progress
from ..utils.progress import step_error_handler
from ..utils.utils import select_run_folders

logger = logging.getLogger(__name__)

# Recorded in the snapshot but not chosen on the form: the version that wrote it, and the
# artifact-removal state each run records for itself.
_NON_FORM_SNAPSHOT_KEYS = ("guppy_version", "removeArtifacts", "artifactsRemovalMethod")


@dataclass
class RunNameBatch:
    """The selected runs that share one run name, with the parameters they run with.

    Attributes
    ----------
    run_name : str
        The run name the runs share.
    input_parameters : dict
        Full pipeline input parameters restricted to the sessions that have this run, with this
        run name's analysis parameters in place.
    artifact_session_folders : list of str
        Sessions whose run recorded that Remove Artifacts was run on it.
    """

    run_name: str
    input_parameters: dict[str, object]
    artifact_session_folders: list[str]


def _read_saved_analysis_parameters(*, run_folder: str, keys: list[str]) -> dict[str, object] | None:
    parameters_path = Path(run_folder) / "GuPPyParamtersUsed.json"
    if not parameters_path.exists():
        return None
    with parameters_path.open() as parameters_file:
        saved = json.load(parameters_file)
    return {key: saved[key] for key in keys if key in saved}


def plan_run_through(*, input_parameters: dict[str, object]) -> list[RunNameBatch]:
    """Split the selected runs by run name and resolve the parameters each run name runs with.

    A run name runs with the analysis parameters its runs saved in ``GuPPyParamtersUsed.json``
    the last time a step ran on them. A run name none of whose runs has saved parameters runs
    with the homepage form's.

    Parameters
    ----------
    input_parameters : dict
        Full pipeline input parameters from the homepage form.

    Returns
    -------
    list of RunNameBatch
        One batch per selected run name, in the order the run names are first selected.

    Raises
    ------
    ValueError
        If runs that share a run name saved different analysis parameters.
    """
    keys = [
        key for key in build_analysis_parameters(inputParameters=input_parameters) if key not in _NON_FORM_SNAPSHOT_KEYS
    ]
    sessions_by_run_name: dict[str, list[str]] = {}
    for session in input_parameters["session_folders"]:
        for run_name in input_parameters["selected_runs"][session]:
            sessions_by_run_name.setdefault(run_name, []).append(session)

    batches = []
    for run_name, sessions in sessions_by_run_name.items():
        restricted = {
            **input_parameters,
            "session_folders": sessions,
            "selected_runs": {session: [run_name] for session in sessions},
        }
        run_folders = [select_run_folders(session, inputParameters=restricted)[0] for session in sessions]
        saved_by_run_folder = {}
        for run_folder in run_folders:
            saved = _read_saved_analysis_parameters(run_folder=run_folder, keys=keys)
            if saved is not None:
                saved_by_run_folder[run_folder] = saved
        # Compared as JSON so that NaN peak-window entries compare equal.
        distinct = {json.dumps(saved, sort_keys=True) for saved in saved_by_run_folder.values()}
        if len(distinct) > 1:
            raise ValueError(
                f"The runs named {run_name!r} saved different parameters, so it is not clear which to run them "
                f"with: {sorted(saved_by_run_folder)}. Rerun a step on all of them with the parameters you want, "
                f"or give the runs that need other parameters their own run name in Label Stores."
            )
        if distinct:
            restricted.update(next(iter(saved_by_run_folder.values())))
        _validate_psth_window_parameters(restricted)
        _validate_psth_significance_parameters(restricted)
        artifact_session_folders = [
            session
            for session, run_folder in zip(sessions, run_folders, strict=True)
            if read_artifact_provenance(destination=run_folder)[0]
        ]
        batches.append(
            RunNameBatch(
                run_name=run_name, input_parameters=restricted, artifact_session_folders=artifact_session_folders
            )
        )
    return batches


@step_error_handler
def run_steps_2_to_4(input_parameters: dict[str, object]) -> None:
    """Run Read Raw Data, Preprocess, and PSTH Computation on every selected run, then Group Analysis.

    Each step runs once per run name, with that run name's parameters (see
    :func:`plan_run_through`), across every run name before the next step starts. Runs that
    recorded Remove Artifacts have their artifacts removed again after Preprocess. Group Analysis
    runs last, on the selected groups, when any are selected.

    Parameters
    ----------
    input_parameters : dict
        Full pipeline input parameters from the homepage form.
    """
    batches = plan_run_through(input_parameters=input_parameters)
    stages: list[tuple[str, str, Callable[[dict[str, object]], None], dict[str, object]]] = []
    for batch in batches:
        stages.append(("Read Raw Data", batch.run_name, run_read_raw_data_step, batch.input_parameters))
    for batch in batches:
        stages.append(("Preprocess", batch.run_name, run_preprocess_step, batch.input_parameters))
    for batch in batches:
        if batch.artifact_session_folders:
            artifact_parameters = {
                **batch.input_parameters,
                "session_folders": batch.artifact_session_folders,
                "selected_runs": {session: [batch.run_name] for session in batch.artifact_session_folders},
            }
            stages.append(("Remove Artifacts", batch.run_name, run_remove_artifacts_step, artifact_parameters))
    for batch in batches:
        stages.append(("PSTH Computation", batch.run_name, run_psth_step, batch.input_parameters))
    run_group_analysis = bool(input_parameters["selected_group_folders"])

    stage_count = len(stages) + int(run_group_analysis)
    for index, (step_title, run_name, run_step, stage_parameters) in enumerate(stages, start=1):
        progress.set_stage(f"{step_title} · {run_name} ({index} of {stage_count})")
        logger.info("Run Steps 2-4: %s for run %r", step_title, run_name)
        run_step(stage_parameters)
    if run_group_analysis:
        progress.set_stage(f"Group Analysis ({stage_count} of {stage_count})")
        run_group_analysis_step(input_parameters)
