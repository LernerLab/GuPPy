"""Per-run-name parameter sets shared across a project.

A run name doubles as the name of a parameter set: every session's run folder with that
name is analyzed with the same parameters. The set is stored once per project, under the
output root folder, so a session labeled with a run name for the first time picks up the
parameters that name already carries elsewhere.
"""

import json
from pathlib import Path

PARAMETER_SETS_FOLDER_NAME = "parameter_sets"


def parameter_set_path(*, output_root_folder: str, run_name: str) -> Path:
    """Return the file that holds the parameter set for ``run_name``.

    Parameters
    ----------
    output_root_folder : str
        Folder the project's output tree is written into.
    run_name : str
        Run name the parameter set belongs to.

    Returns
    -------
    Path
        ``<output_root_folder>/parameter_sets/<run_name>.json``.
    """
    return Path(output_root_folder) / PARAMETER_SETS_FOLDER_NAME / f"{run_name}.json"


def read_parameter_set(*, output_root_folder: str, run_name: str) -> dict[str, object] | None:
    """Read the saved parameter set for ``run_name``.

    Parameters
    ----------
    output_root_folder : str
        Folder the project's output tree is written into.
    run_name : str
        Run name the parameter set belongs to.

    Returns
    -------
    dict or None
        The saved analysis parameters, or None when no set has been saved under this name.
    """
    path = parameter_set_path(output_root_folder=output_root_folder, run_name=run_name)
    if not path.exists():
        return None
    with path.open() as parameters_file:
        return json.load(parameters_file)


def write_parameter_set(*, output_root_folder: str, run_name: str, analysis_parameters: dict[str, object]) -> None:
    """Save ``analysis_parameters`` as the parameter set for ``run_name``.

    The artifact-removal keys are left out: they record what was done to one run folder,
    not a parameter the run name carries.

    Parameters
    ----------
    output_root_folder : str
        Folder the project's output tree is written into.
    run_name : str
        Run name the parameter set belongs to.
    analysis_parameters : dict
        Snapshot from :func:`guppy.orchestration.save_parameters.build_analysis_parameters`.
    """
    path = parameter_set_path(output_root_folder=output_root_folder, run_name=run_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    parameter_set = {
        key: value
        for key, value in analysis_parameters.items()
        if key not in {"removeArtifacts", "artifactsRemovalMethod"}
    }
    with path.open("w") as parameters_file:
        json.dump(parameter_set, parameters_file, indent=4)


def selected_run_names(*, inputParameters: dict[str, object]) -> list[str]:
    """Return the distinct run names the run selection names, in selection order.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``selected_runs``, read as empty when absent.

    Returns
    -------
    list of str
        Each selected run name once.
    """
    selected_runs = inputParameters.get("selected_runs") or {}
    return list(dict.fromkeys(run_name for run_names in selected_runs.values() for run_name in run_names))


def saved_parameter_sets(*, output_root_folder: str, run_names: list[str]) -> dict[str, dict[str, object]]:
    """Return the saved parameter set of each run name in ``run_names`` that has one.

    Parameters
    ----------
    output_root_folder : str
        Folder the project's output tree is written into.
    run_names : list of str
        Run names to look up.

    Returns
    -------
    dict
        Mapping from run name to its saved analysis parameters, for the names that have a set.
    """
    parameter_sets = {}
    for run_name in run_names:
        parameter_set = read_parameter_set(output_root_folder=output_root_folder, run_name=run_name)
        if parameter_set is not None:
            parameter_sets[run_name] = parameter_set
    return parameter_sets


def split_by_parameter_set(*, inputParameters: dict[str, object]) -> list[dict[str, object]]:
    """Split one step's input parameters into one copy per parameter set it runs with.

    When the selected runs carry at most one saved parameter set between them, the form's
    parameters apply to every selected run and ``inputParameters`` is returned unchanged.
    When they carry several, each run name gets its own copy: restricted to the sessions
    and runs with that name, and with its saved parameter set in place of the form's
    values. A run name with no saved set keeps the form's values.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``selected_runs``, ``session_folders`` and
        ``output_root_folder``.

    Returns
    -------
    list of dict
        The input parameters for each parameter set, in the order the run names were selected.
    """
    run_names = selected_run_names(inputParameters=inputParameters)
    parameter_sets = saved_parameter_sets(output_root_folder=inputParameters["output_root_folder"], run_names=run_names)
    if len(parameter_sets) <= 1:
        return [inputParameters]

    split = []
    for run_name in run_names:
        selected_runs = {
            session: [run_name]
            for session, session_run_names in inputParameters["selected_runs"].items()
            if run_name in session_run_names
        }
        split.append(
            {
                **inputParameters,
                **parameter_sets.get(run_name, {}),
                "session_folders": [
                    session for session in inputParameters["session_folders"] if session in selected_runs
                ],
                "selected_runs": selected_runs,
            }
        )
    return split
