import json
import logging
from importlib.metadata import version
from pathlib import Path

from guppy.utils.utils import (
    discover_run_folders,
    run_directory_root,
    select_run_folders,
)

from .assigned_parameters import split_by_assigned_parameters

logger = logging.getLogger(__name__)

DEFAULT_ARTIFACTS_REMOVAL_METHOD = "replace with NaN"


def read_artifact_provenance(*, destination: str) -> tuple[bool, str]:
    """
    Read the recorded artifact-removal state of one output directory.

    Parameters
    ----------
    destination : str
        Output directory holding a ``GuPPyParamtersUsed.json`` snapshot.

    Returns
    -------
    remove_artifacts : bool
        Whether the Remove Artifacts step has been run on this directory.
    artifacts_removal_method : str
        The method recorded for this directory.
    """
    parameters_path = Path(destination) / "GuPPyParamtersUsed.json"
    if not parameters_path.exists():
        return False, DEFAULT_ARTIFACTS_REMOVAL_METHOD

    with parameters_path.open() as parameters_file:
        parameters = json.load(parameters_file)
    return (
        parameters.get("removeArtifacts", False),
        parameters.get("artifactsRemovalMethod", DEFAULT_ARTIFACTS_REMOVAL_METHOD),
    )


def record_artifact_provenance(
    *, destination: str, remove_artifacts: bool | None = None, artifacts_removal_method: str | None = None
) -> None:
    """
    Update the artifact-removal state recorded for one output directory.

    Rewrites only the artifact keys of the directory's existing snapshot, leaving every
    other recorded parameter untouched.

    Parameters
    ----------
    destination : str
        Output directory holding a ``GuPPyParamtersUsed.json`` snapshot.
    remove_artifacts : bool, optional
        New artifact-removal state. When None, the recorded value is kept.
    artifacts_removal_method : str, optional
        New artifact-removal method. When None, the recorded value is kept.
    """
    parameters_path = Path(destination) / "GuPPyParamtersUsed.json"
    with parameters_path.open() as parameters_file:
        parameters = json.load(parameters_file)

    recorded_removal, recorded_method = read_artifact_provenance(destination=destination)
    parameters["removeArtifacts"] = recorded_removal if remove_artifacts is None else remove_artifacts
    parameters["artifactsRemovalMethod"] = (
        recorded_method if artifacts_removal_method is None else artifacts_removal_method
    )

    with parameters_path.open("w") as parameters_file:
        json.dump(parameters, parameters_file, indent=4)
    logger.info("Artifact provenance updated at %s", destination)


def record_grouping(*, destination: str, group_by: list[str], unit_of_analysis: str) -> None:
    """
    Update the grouping recorded for one output directory.

    Rewrites only ``group_by`` and ``unit_of_analysis`` in the directory's existing snapshot,
    leaving every other recorded parameter untouched.

    Parameters
    ----------
    destination : str
        Output directory holding a ``GuPPyParamtersUsed.json`` snapshot.
    group_by : list of str
        The columns the run was grouped by.
    unit_of_analysis : str
        The unit of analysis the run's groups were averaged into.
    """
    parameters_path = Path(destination) / "GuPPyParamtersUsed.json"
    with parameters_path.open() as parameters_file:
        parameters = json.load(parameters_file)

    parameters["group_by"] = list(group_by)
    parameters["unit_of_analysis"] = unit_of_analysis

    with parameters_path.open("w") as parameters_file:
        json.dump(parameters, parameters_file, indent=4)
    logger.info("Grouping recorded at %s", destination)


def build_analysis_parameters(*, inputParameters: dict[str, object]) -> dict[str, object]:
    """
    Build the analysis-parameter snapshot written to ``GuPPyParamtersUsed.json``.

    The two artifact keys are placeholders here; :func:`write_analysis_parameters`
    resolves them per destination.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters.

    Returns
    -------
    dict
        The analysis parameters, in the order they are written to the file.
    """
    return {
        "guppy_version": version("guppy-neuro"),
        "combine_data": inputParameters["combine_data"],
        "isosbestic_control": inputParameters["isosbestic_control"],
        "control_fit_method": inputParameters["control_fit_method"],
        "pair_timestamps_channel": inputParameters["pair_timestamps_channel"],
        "controlFitWindowMode": inputParameters["controlFitWindowMode"],
        "controlFitWindowStart": inputParameters["controlFitWindowStart"],
        "controlFitWindowEnd": inputParameters["controlFitWindowEnd"],
        "photobleaching_detrend": inputParameters["photobleaching_detrend"],
        "timeForLightsTurnOn": inputParameters["timeForLightsTurnOn"],
        "filter_window": inputParameters["filter_window"],
        # Resolved per destination by write_analysis_parameters; listed here to fix
        # their position in the file.
        "removeArtifacts": None,
        "artifactsRemovalMethod": None,
        "zscore_method": inputParameters["zscore_method"],
        "baselineWindowStart": inputParameters["baselineWindowStart"],
        "baselineWindowEnd": inputParameters["baselineWindowEnd"],
        "nSecPrev": inputParameters["nSecPrev"],
        "nSecPost": inputParameters["nSecPost"],
        "computeCorr": inputParameters["computeCorr"],
        "useTransientsAsEvents": inputParameters["useTransientsAsEvents"],
        "timeInterval": inputParameters["timeInterval"],
        "bin_psth_trials": inputParameters["bin_psth_trials"],
        "use_time_or_trials": inputParameters["use_time_or_trials"],
        "baselineCorrectionStart": inputParameters["baselineCorrectionStart"],
        "baselineCorrectionEnd": inputParameters["baselineCorrectionEnd"],
        "peak_startPoint": inputParameters["peak_startPoint"],
        "peak_endPoint": inputParameters["peak_endPoint"],
        "computePsthSignificance": inputParameters["computePsthSignificance"],
        "psthComparisonsA": inputParameters["psthComparisonsA"],
        "psthComparisonsB": inputParameters["psthComparisonsB"],
        "psthSignificanceAlpha": inputParameters["psthSignificanceAlpha"],
        "psthBootstrapResamples": inputParameters["psthBootstrapResamples"],
        "group_by": list(inputParameters["group_by"]),
        "unit_of_analysis": inputParameters["unit_of_analysis"],
        "auc_units": inputParameters["auc_units"],
        "selectForComputePsth": inputParameters["selectForComputePsth"],
        "selectForTransientsComputation": inputParameters["selectForTransientsComputation"],
        "moving_window": inputParameters["moving_window"],
        "highAmpFilt": inputParameters["highAmpFilt"],
        "transientsThresh": inputParameters["transientsThresh"],
        "transient_detection_method": inputParameters["transient_detection_method"],
        "transient_minimum_rise": inputParameters["transient_minimum_rise"],
        "computeBinnedMetrics": inputParameters["computeBinnedMetrics"],
        "binnedMetricsWidth": inputParameters["binnedMetricsWidth"],
    }


def write_analysis_parameters(
    *,
    destination: str,
    analysis_parameters: dict[str, object],
    remove_artifacts: bool | None = None,
    artifacts_removal_method: str | None = None,
) -> None:
    """
    Write one ``GuPPyParamtersUsed.json`` snapshot, resolving its artifact keys.

    Parameters
    ----------
    destination : str
        Directory the snapshot is written into.
    analysis_parameters : dict
        Snapshot from :func:`build_analysis_parameters`.
    remove_artifacts : bool, optional
        Recorded artifact-removal state to write. When None, the destination keeps
        whatever it already recorded.
    artifacts_removal_method : str, optional
        Recorded artifact-removal method to write. When None, the destination keeps
        whatever it already recorded.
    """
    recorded_removal, recorded_method = read_artifact_provenance(destination=destination)
    destinationParameters = dict(analysis_parameters)
    destinationParameters["removeArtifacts"] = recorded_removal if remove_artifacts is None else remove_artifacts
    destinationParameters["artifactsRemovalMethod"] = (
        recorded_method if artifacts_removal_method is None else artifacts_removal_method
    )
    with (Path(destination) / "GuPPyParamtersUsed.json").open("w") as parameters_file:
        json.dump(destinationParameters, parameters_file, indent=4)
    logger.info("Input Parameters file saved at %s", destination)


def save_parameters(
    inputParameters: dict[str, object],
    *,
    remove_artifacts: bool | None = None,
    artifacts_removal_method: str | None = None,
) -> None:
    """
    Write the analysis configuration JSON to each selected output directory.

    For every session listed under ``inputParameters['session_folders']`` the
    configuration is written into each output directory selected by the
    ``selected_runs`` filter. When the card is set to Run From Assignments, each
    output directory is written with the parameters assigned to it. When a session has
    no output directories yet (e.g. parameters are saved before Label Stores (Step 1)
    creates any output directories), the file is written into the output base
    directory instead — or, under the inside-the-session layout, at the session root.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; a subset of keys is written to
        ``GuPPyParamtersUsed.json``.
    remove_artifacts : bool, optional
        Recorded artifact-removal state to write. When None, each destination
        keeps whatever it already recorded.
    artifacts_removal_method : str, optional
        Recorded artifact-removal method to write. When None, each destination
        keeps whatever it already recorded.
    """
    logger.debug("Saving Input Parameters file.")
    for parameter_set_inputs in split_by_assigned_parameters(inputParameters=inputParameters):
        _save_parameter_set(
            inputParameters=parameter_set_inputs,
            remove_artifacts=remove_artifacts,
            artifacts_removal_method=artifacts_removal_method,
        )

    logger.info("#" * 400)
    logger.info("Input Parameters File Saved.")


def _save_parameter_set(
    *,
    inputParameters: dict[str, object],
    remove_artifacts: bool | None,
    artifacts_removal_method: str | None,
) -> None:
    """Write one set of parameters into its selected output directories."""
    analysisParameters = build_analysis_parameters(inputParameters=inputParameters)
    output_root_folder = inputParameters.get("output_root_folder")
    input_root_folder = inputParameters.get("input_root_folder")
    for session in inputParameters["session_folders"]:
        # Fall back to the directory the run folders will be created in when none exist
        # yet, so parameter saving can still run before Label Stores (Step 1) creates them.
        if not discover_run_folders(
            session, output_root_folder=output_root_folder, input_root_folder=input_root_folder
        ):
            destinations = [
                run_directory_root(
                    session_path=session, output_root_folder=output_root_folder, input_root_folder=input_root_folder
                )
            ]
        else:
            destinations = select_run_folders(session, inputParameters=inputParameters)
        for destination in destinations:
            write_analysis_parameters(
                destination=destination,
                analysis_parameters=analysisParameters,
                remove_artifacts=remove_artifacts,
                artifacts_removal_method=artifacts_removal_method,
            )
