"""The homepage card listing which steps each selected session's runs have finished."""

from pathlib import Path

import pandas as pd
import panel as pn

from .input_parameters import SECTION_STYLES
from .step_status import DONE_COLOR, NOT_RUN_COLOR, OUT_OF_DATE_COLOR
from ..utils.completed_steps import read_completed_steps, summarize_step
from ..utils.utils import parse_run_name

NOT_RUN = "–"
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
        per step reading ``"–"`` (not run), ``"✓ Nov 30, 09:10"`` or ``"⚠ Out of date"``.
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
                    finished_at = summary.finished_at.astimezone()
                    row[title] = f"✓ {finished_at:%b} {finished_at.day}, {finished_at:%H:%M}"
            rows.append(row)
    return pd.DataFrame(rows, columns=["Session", "Run", "Selected", *step_titles.values()])


# Step titles wrap onto two lines so a column is as wide as its dates, not its longest title, and
# cells get room on either side so neighboring columns do not run together.
_TABLE_STYLESHEET = """
.tabulator-col-title { white-space: normal !important; text-overflow: clip !important; }
.tabulator .tabulator-tableholder .tabulator-table .tabulator-row .tabulator-cell { padding: 6px 12px !important; }
.tabulator .tabulator-header .tabulator-col .tabulator-col-content { padding: 6px 12px !important; }
"""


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
            "Each row is one run of a selected session. Under each step is the time it last "
            "finished in that run, or *Out of date* when a step it builds on has run again since, "
            "so it needs running again too. Click a column heading to sort by it, for example to "
            "bring together the runs that still need PSTH Computation.",
            sizing_mode="stretch_width",
        )
        step_columns = list(step_titles.values())
        self.table = pn.widgets.Tabulator(
            pd.DataFrame(columns=["Session", "Run", "Selected", *step_columns]),
            show_index=False,
            disabled=True,
            frozen_columns=["Session", "Run"],
            text_align={"Selected": "center", **{title: "center" for title in step_columns}},
            header_align={"Selected": "center", **{title: "center" for title in step_columns}},
            widths={"Session": 200, "Run": 130, "Selected": 100, **{title: 150 for title in step_columns}},
            pagination="local",
            page_size=25,
            stylesheets=[_TABLE_STYLESHEET],
            sizing_mode="stretch_width",
        )
        self.table.style.map(_cell_color, subset=step_columns)
        self.card = pn.Card(
            pn.WidgetBox(self.note, self.table, sizing_mode="stretch_width", styles=SECTION_STYLES),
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
