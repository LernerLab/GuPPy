"""The homepage card listing which steps each selected session's runs have finished."""

from pathlib import Path

import pandas as pd
import panel as pn

from .step_status import DONE_COLOR, NOT_RUN_COLOR, OUT_OF_DATE_COLOR
from ..utils.completed_steps import read_completed_steps, summarize_step
from ..utils.utils import parse_run_name

NOT_RUN = "Not run"
OUT_OF_DATE = "⚠ Out of date"
NO_RUNS = "No runs yet"


def build_session_status_table(
    *,
    run_folders_by_session: dict[str, list[str]],
    selected_run_folders: list[str],
    input_root_folder: str | None,
    step_titles: dict[str, str],
) -> pd.DataFrame:
    """Tabulate where each step stands in every run of the given sessions.

    Parameters
    ----------
    run_folders_by_session : dict of str to list of str
        Each session folder's run folders; a session with no runs gets a row of its own.
    selected_run_folders : list of str
        The run folders currently selected for analysis.
    input_root_folder : str or None
        Folder the sessions sit under, which their names are shown relative to; None only
        when there are no sessions.
    step_titles : dict of str to str
        The column title of each recorded run step, keyed by step name, in column order.

    Returns
    -------
    pandas.DataFrame
        One row per run, with ``Session``, ``Run`` and ``Selected`` columns followed by a column
        per step reading ``"Not run"``, ``"✓ <date> <time>"`` or ``"⚠ Out of date"``.
    """
    selected = {str(Path(folder)) for folder in selected_run_folders}
    rows = []
    for session, run_folders in run_folders_by_session.items():
        session_name = Path(session).relative_to(input_root_folder).as_posix()
        if not run_folders:
            rows.append(
                {
                    "Session": session_name,
                    "Run": NO_RUNS,
                    "Selected": "",
                    **{title: NOT_RUN for title in step_titles.values()},
                }
            )
        for run_folder in run_folders:
            completed_steps = read_completed_steps(folder=run_folder)
            row = {
                "Session": session_name,
                "Run": parse_run_name(run_folder),
                "Selected": "✓" if str(Path(run_folder)) in selected else "",
            }
            for step, title in step_titles.items():
                summary = summarize_step(step=step, folders_completed_steps=[completed_steps])
                if summary.completed_count == 0:
                    row[title] = NOT_RUN
                elif summary.newer_upstream_step is not None:
                    row[title] = OUT_OF_DATE
                else:
                    row[title] = f"✓ {summary.finished_at.astimezone():%Y-%m-%d %H:%M}"
            rows.append(row)
    return pd.DataFrame(rows, columns=["Session", "Run", "Selected", *step_titles.values()])


def _cell_color(value: str) -> str:
    if value.startswith("✓"):
        return f"color: {DONE_COLOR}"
    if value == OUT_OF_DATE:
        return f"color: {OUT_OF_DATE_COLOR}"
    return f"color: {NOT_RUN_COLOR}"


class SessionStatusTable:
    """A card with one row per run of the selected sessions and a column per run step.

    Parameters
    ----------
    step_titles : dict of str to str
        The column title of each recorded run step, keyed by step name, in column order.
    styles : dict
        CSS styles for the card body.
    """

    def __init__(self, *, step_titles: dict[str, str], styles: dict[str, str]) -> None:
        self.step_titles = step_titles
        self.note = pn.pane.Markdown(
            "Which steps each run of the selected sessions has finished, read from the "
            "`completed_steps.json` in its run folder. A step reads out of date when a step "
            "before it has run again since. Type in a column's header to filter it, for example "
            "`Not run` under PSTH Computation.",
            sizing_mode="stretch_width",
        )
        self.table = pn.widgets.Tabulator(
            pd.DataFrame(columns=["Session", "Run", "Selected", *step_titles.values()]),
            show_index=False,
            disabled=True,
            header_filters=True,
            pagination="local",
            page_size=25,
            sizing_mode="stretch_width",
        )
        self.table.style.map(_cell_color, subset=list(step_titles.values()))
        self.card = pn.Card(
            pn.Column(self.note, self.table, sizing_mode="stretch_width"),
            title="Session Status",
            styles=styles,
            sizing_mode="stretch_width",
        )

    def show(
        self,
        *,
        run_folders_by_session: dict[str, list[str]],
        selected_run_folders: list[str],
        input_root_folder: str | None,
    ) -> None:
        """Re-read the runs' records into the table.

        Parameters
        ----------
        run_folders_by_session : dict of str to list of str
            Each selected session folder's run folders.
        selected_run_folders : list of str
            The run folders currently selected for analysis.
        input_root_folder : str or None
            Folder the sessions sit under, which their names are shown relative to; None only
            when there are no sessions.
        """
        self.table.value = build_session_status_table(
            run_folders_by_session=run_folders_by_session,
            selected_run_folders=selected_run_folders,
            input_root_folder=input_root_folder,
            step_titles=self.step_titles,
        )
