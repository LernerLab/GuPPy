"""Parameters assigned to individual runs, for analyzing sessions with different parameters together.

The Parameter Selection card has three modes. In live mode every step runs with the card's values.
In assign mode the card's values are written to the selected runs' ``GuPPyAssignedParameters.json``
and no step runs. In assigned mode every step reads each selected run's parameters from that file.
The file is written only by assigning, so it stays apart from the ``GuPPyParamtersUsed.json``
provenance snapshot that every step rewrites.
"""

import json
from pathlib import Path

from guppy.utils.utils import parse_run_name, select_run_folders

ASSIGNED_PARAMETERS_FILENAME = "GuPPyAssignedParameters.json"
LIVE_MODE = "live"
ASSIGN_MODE = "assign"
ASSIGNED_MODE = "assigned"

# Recorded per run folder by the steps that act on it, not chosen by the user, and the grouping,
# which describes how runs are combined across sessions, not how one run is analyzed.
_NOT_ASSIGNED_KEYS = {"guppy_version", "removeArtifacts", "artifactsRemovalMethod", "group_by", "unit_of_analysis"}


def read_assigned_parameters(*, run_folder: str) -> dict[str, object] | None:
    """Read the parameters assigned to one run folder.

    Parameters
    ----------
    run_folder : str
        Run (output) directory.

    Returns
    -------
    dict or None
        The assigned analysis parameters, or None when the run has none assigned.
    """
    path = Path(run_folder) / ASSIGNED_PARAMETERS_FILENAME
    if not path.exists():
        return None
    with path.open() as parameters_file:
        return json.load(parameters_file)


def assign_parameters(*, inputParameters: dict[str, object], analysis_parameters: dict[str, object]) -> list[str]:
    """Assign analysis parameters to every selected run folder.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``session_folders`` and ``selected_runs``.
    analysis_parameters : dict
        Snapshot from :func:`guppy.orchestration.save_parameters.build_analysis_parameters`.

    Returns
    -------
    list of str
        The run folders the parameters were assigned to.

    Raises
    ------
    ValueError
        When a session with runs has none selected.
    """
    run_folders = _selected_run_folders(inputParameters=inputParameters)
    assigned = {key: value for key, value in analysis_parameters.items() if key not in _NOT_ASSIGNED_KEYS}
    for run_folder in run_folders:
        with (Path(run_folder) / ASSIGNED_PARAMETERS_FILENAME).open("w") as parameters_file:
            json.dump(assigned, parameters_file, indent=4)
    return run_folders


def unassign_parameters(*, inputParameters: dict[str, object]) -> list[str]:
    """Remove the assigned parameters from every selected run folder.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``session_folders`` and ``selected_runs``.

    Returns
    -------
    list of str
        The selected run folders.

    Raises
    ------
    ValueError
        When a session with runs has none selected.
    """
    run_folders = _selected_run_folders(inputParameters=inputParameters)
    for run_folder in run_folders:
        (Path(run_folder) / ASSIGNED_PARAMETERS_FILENAME).unlink(missing_ok=True)
    return run_folders


def split_by_assigned_parameters(*, inputParameters: dict[str, object]) -> list[dict[str, object]]:
    """Split one step's input parameters into one copy per distinct set of parameters it runs with.

    In live mode (``parameter_mode`` absent or ``"live"``) the card's parameters apply to every
    selected run and ``inputParameters`` is returned unchanged. In assigned mode the selected
    runs are grouped by their assigned parameters, and each group gets a copy restricted to its
    sessions and runs, with its assigned parameters in place of the card's. No step runs in
    assign mode.

    Parameters
    ----------
    inputParameters : dict
        Full pipeline input parameters; uses ``parameter_mode``, ``session_folders`` and
        ``selected_runs``.

    Returns
    -------
    list of dict
        The input parameters for each distinct set, in the order its first run was selected.

    Raises
    ------
    ValueError
        When the card is in assign mode, when a selected run has no assigned parameters, or
        when Combine Data would merge runs that share a run name but were assigned different
        parameters.
    """
    parameter_mode = inputParameters.get("parameter_mode", LIVE_MODE)
    if parameter_mode == LIVE_MODE:
        return [inputParameters]
    if parameter_mode == ASSIGN_MODE:
        raise ValueError(
            "Steps do not run while the Parameter Selection card is set to Assign to Runs. Switch it to "
            "Run From Assignments to run the selected runs with their assigned parameters, or to Live From "
            "Card to run them with the card's values."
        )

    groups = {}
    unassigned = []
    for session in inputParameters["session_folders"]:
        for run_folder in select_run_folders(session, inputParameters=inputParameters):
            assigned = read_assigned_parameters(run_folder=run_folder)
            if assigned is None:
                unassigned.append(run_folder)
                continue
            signature = json.dumps(assigned, sort_keys=True)
            group = groups.setdefault(signature, {"assigned": assigned, "selected_runs": {}})
            group["selected_runs"].setdefault(session, []).append(parse_run_name(run_folder))
    if unassigned:
        listed = "\n".join(unassigned)
        raise ValueError(
            f"The card is set to Run From Assignments, but these runs have no parameters assigned:\n{listed}\n"
            "Assign them in Assign to Runs, or switch the card to Live From Card."
        )
    _validate_combined_runs_share_parameters(groups=list(groups.values()))

    return [
        {
            **inputParameters,
            **group["assigned"],
            "session_folders": [
                session for session in inputParameters["session_folders"] if session in group["selected_runs"]
            ],
            "selected_runs": group["selected_runs"],
        }
        for group in groups.values()
    ]


def _selected_run_folders(*, inputParameters: dict[str, object]) -> list[str]:
    """Return the selected run folders across all sessions."""
    return [
        run_folder
        for session in inputParameters["session_folders"]
        for run_folder in select_run_folders(session, inputParameters=inputParameters)
    ]


def _validate_combined_runs_share_parameters(*, groups: list[dict[str, object]]) -> None:
    """Refuse a Combine Data run whose same-named runs were assigned different parameters."""
    groups_by_run_name = {}
    for index, group in enumerate(groups):
        for run_names in group["selected_runs"].values():
            for run_name in run_names:
                groups_by_run_name.setdefault(run_name, set()).add(index)
    for run_name, group_indices in groups_by_run_name.items():
        combined = any(groups[index]["assigned"]["combine_data"] for index in group_indices)
        if combined and len(group_indices) > 1:
            raise ValueError(
                f"Combine Data merges the sessions of run name '{run_name}', but those runs were assigned "
                "different parameters. Assign one set of parameters to every run with this name, or turn "
                "off Combine Data."
            )
