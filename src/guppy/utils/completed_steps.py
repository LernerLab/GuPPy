"""The record of which pipeline steps have finished in a run or group folder, and when.

Each step that leaves results on disk writes its name and finishing time into the
``completed_steps.json`` of every folder it worked on, so a reopened GuPPy can show how far
through the pipeline the selected folders are. A step whose upstream step finished after it
worked from outputs that have since been replaced, so it reads as out of date.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .utils import group_member_run_folders, read_group_members

COMPLETED_STEPS_FILENAME = "completed_steps.json"

# The steps each step reads the outputs of. A step is out of date once any step upstream of it,
# directly or through another step, has finished more recently than it did.
UPSTREAM_STEPS = {
    "label_stores": (),
    "read_raw_data": ("label_stores",),
    "preprocess": ("read_raw_data",),
    "select_artifact_windows": ("read_raw_data",),
    "remove_artifacts": ("preprocess", "select_artifact_windows"),
    "tonic_analysis": ("preprocess", "remove_artifacts"),
    "psth": ("preprocess", "remove_artifacts"),
    "label_groups": (),
    "group_analysis": ("psth", "label_groups"),
    "input_metadata": (),
    "export_nwb": ("psth", "input_metadata"),
}


@dataclass(frozen=True)
class StepSummary:
    """Where one step stands across a set of folders.

    Attributes
    ----------
    completed_count : int
        How many of the folders record the step as finished.
    folder_count : int
        How many folders were summarized.
    finished_at : datetime or None
        When the step last finished in any of the folders, or None when it finished in none.
    newer_upstream_step : str or None
        An upstream step that finished after this one in some folder, making this step out of
        date there, or None when the step is current everywhere it finished.
    """

    completed_count: int
    folder_count: int
    finished_at: datetime | None
    newer_upstream_step: str | None


def read_completed_steps(*, folder: str) -> dict[str, datetime]:
    """Return when each step last finished in a folder.

    Parameters
    ----------
    folder : str
        Run or group folder.

    Returns
    -------
    dict of str to datetime
        Finishing time keyed by step name; empty when the folder records no finished step.
    """
    record_path = Path(folder) / COMPLETED_STEPS_FILENAME
    if not record_path.exists():
        return {}
    with record_path.open() as record_file:
        record = json.load(record_file)
    return {step: datetime.fromisoformat(finished_at) for step, finished_at in record.items()}


def _write_completed_steps(*, folder: str, completed_steps: dict[str, datetime]) -> None:
    record = {step: finished_at.isoformat() for step, finished_at in completed_steps.items()}
    with (Path(folder) / COMPLETED_STEPS_FILENAME).open("w") as record_file:
        json.dump(record, record_file, indent=4)


def record_step_completion(*, folders: list[str], step: str) -> None:
    """Record that a step has just finished in each of the folders.

    Parameters
    ----------
    folders : list of str
        Run or group folders the step worked on.
    step : str
        A key of ``UPSTREAM_STEPS``.
    """
    finished_at = datetime.now().astimezone()
    for folder in folders:
        completed_steps = read_completed_steps(folder=folder)
        completed_steps[step] = finished_at
        _write_completed_steps(folder=folder, completed_steps=completed_steps)


def clear_step_completion(*, folders: list[str], step: str) -> None:
    """Remove a step's record from each of the folders, as it starts overwriting their outputs.

    Parameters
    ----------
    folders : list of str
        Run or group folders the step is about to work on.
    step : str
        A key of ``UPSTREAM_STEPS``.
    """
    for folder in folders:
        completed_steps = read_completed_steps(folder=folder)
        if step in completed_steps:
            del completed_steps[step]
            _write_completed_steps(folder=folder, completed_steps=completed_steps)


def read_group_completed_steps(*, group_folder: str) -> dict[str, datetime]:
    """Return the steps finished for a group, including those of the runs it averages.

    A group's own folder records only the group steps; the run steps its results depend on are
    recorded in its member run folders. For a run step, the latest finishing time across the
    members is taken, since any member's newer output makes the group's average out of date.

    Parameters
    ----------
    group_folder : str
        Group folder holding a membership manifest.

    Returns
    -------
    dict of str to datetime
        Finishing time keyed by step name.
    """
    completed_steps: dict[str, datetime] = {}
    for member_run_folder in group_member_run_folders(members=read_group_members(group_folder=group_folder)):
        for step, finished_at in read_completed_steps(folder=member_run_folder).items():
            if step not in completed_steps or finished_at > completed_steps[step]:
                completed_steps[step] = finished_at
    completed_steps.update(read_completed_steps(folder=group_folder))
    return completed_steps


def _all_upstream_steps(step: str) -> list[str]:
    upstream_steps = []
    for upstream_step in UPSTREAM_STEPS[step]:
        for ancestor in [upstream_step, *_all_upstream_steps(upstream_step)]:
            if ancestor not in upstream_steps:
                upstream_steps.append(ancestor)
    return upstream_steps


def summarize_step(*, step: str, folders_completed_steps: list[dict[str, datetime]]) -> StepSummary:
    """Summarize where a step stands across several folders.

    Parameters
    ----------
    step : str
        A key of ``UPSTREAM_STEPS``.
    folders_completed_steps : list of dict of str to datetime
        Each folder's finished steps, as returned by :func:`read_completed_steps`.

    Returns
    -------
    StepSummary
        How many folders finished the step, when it last finished, and an upstream step that
        finished after it, if any.
    """
    upstream_steps = _all_upstream_steps(step)
    finishing_times = []
    # The most recently finished of the upstream steps that are newer than this one, since that
    # is the rerun the user is most likely to recognize.
    newer_upstream_step = None
    newer_upstream_finished_at = None
    for completed_steps in folders_completed_steps:
        if step not in completed_steps:
            continue
        finished_at = completed_steps[step]
        finishing_times.append(finished_at)
        for upstream_step in upstream_steps:
            upstream_finished_at = completed_steps.get(upstream_step)
            if upstream_finished_at is None or upstream_finished_at <= finished_at:
                continue
            if newer_upstream_finished_at is None or upstream_finished_at > newer_upstream_finished_at:
                newer_upstream_step = upstream_step
                newer_upstream_finished_at = upstream_finished_at
    return StepSummary(
        completed_count=len(finishing_times),
        folder_count=len(folders_completed_steps),
        finished_at=max(finishing_times) if finishing_times else None,
        newer_upstream_step=newer_upstream_step,
    )
