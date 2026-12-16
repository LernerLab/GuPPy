"""Label Groups page: record facts about each session.

The page shows the project's session table as a spreadsheet grid, one row per selected session beside the
columns the user has defined; the table's other rows are kept in the file but not shown. Cells are typed into,
filled by dragging, cleared, copied and pasted; columns are inserted, renamed and deleted, and rows deleted, in
the grid itself. Every change is written to the CSV as it is made. The homepage's Group By and Unit of Analysis
choices offer the table's columns; the grid flags the selected sessions with no value in a chosen column. Each
session's selected run names and recording sites are shown read-only beside it, and the recording sites of a
group whose members record from different sites are flagged; a legend under the grid counts each kind of flag
shown.
"""

import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import panel as pn

from .input_parameters import offer_columns, offer_unit_columns
from .spreadsheet import Spreadsheet
from ..analysis.io_utils import read_fiber_stores, recording_site_from_channel_label
from ..utils.completed_steps import record_step_completion
from ..utils.session_table import (
    RECORDING_SITES_COLUMN,
    RUN_NAME_COLUMN,
    SESSION_COLUMN,
    SESSION_TABLE_FILENAME,
    session_key,
    update_session_table,
    write_session_table,
)
from ..utils.stores_list import STORES_LIST_FILENAME
from ..utils.utils import run_folder_for_run

logger = logging.getLogger(__name__)

_INTRODUCTION = (
    "Record the facts about each session that you will group by, such as the subject, its sex, or the "
    "treatment. The homepage's Significance Testing section then offers these columns to group by and as the "
    f"unit of analysis. The table is saved as <code>{SESSION_TABLE_FILENAME}</code> in the output root folder, "
    "where a spreadsheet program can also edit it while this page is closed."
)

# The swatches match the flagged cells' colors in spreadsheet.css.
_LEGEND_ITEM = (
    '<span style="display: inline-flex; align-items: center; gap: 6px; margin-right: 20px;">'
    '<span style="width: 12px; height: 12px; border-radius: 2px; background-color: {background}; '
    'box-shadow: inset 0 0 0 1px {border};"></span>{text}</span>'
)
_MISSING_SWATCH = {"background": "#fdecea", "border": "rgba(180, 35, 24, 0.35)"}
_MIXED_SITES_SWATCH = {"background": "#faeeda", "border": "rgba(186, 117, 23, 0.5)"}


def merge_shown_rows(*, table: pd.DataFrame, shown: pd.DataFrame, previous_sessions: list[str]) -> pd.DataFrame:
    """Fold an edit of the rows shown in the grid back into the whole session table.

    The grid reports only its new contents, and each edit changes one thing: cells, one column inserted or
    deleted, one column renamed, or rows deleted. A rename keeps the column's position, so columns are matched
    by position when their number is unchanged; otherwise a new column is empty in the rows not shown, and a
    deleted one is dropped from them too.

    Parameters
    ----------
    table : pandas.DataFrame
        The whole session table before the edit, whose columns are the ones the grid showed.
    shown : pandas.DataFrame
        The rows the grid shows after the edit, without the run names and recording sites shown beside them.
    previous_sessions : list of str
        The sessions the grid showed before the edit; those no longer shown were deleted.

    Returns
    -------
    pandas.DataFrame
        The whole session table after the edit, its rows in their previous order.
    """
    if len(shown.columns) == len(table.columns):
        table = table.set_axis(list(shown.columns), axis="columns")
    else:
        table = table.reindex(columns=list(shown.columns), fill_value="")
    deleted = set(previous_sessions) - set(shown[SESSION_COLUMN])
    table = table[~table[SESSION_COLUMN].isin(deleted)].set_index(SESSION_COLUMN)
    table.loc[shown[SESSION_COLUMN]] = shown.set_index(SESSION_COLUMN)
    return table.reset_index()


class GroupLabelingPage:
    """Panel page for editing a project's session table and choosing the columns groups are made by.

    Opening the page creates the table, or adds a row for each given session folder it does not
    list yet, and writes that to disk. The grid shows only the given sessions' rows. Every later
    change is written to disk as it is made.

    Parameters
    ----------
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder, which holds the table.
    session_folders : list of str
        The session folders selected on the homepage.
    selected_runs : dict of str to list of str
        The run names selected on the homepage for each session folder, shown read-only beside the
        sessions and offered for grouping by run name. The recording sites of the runs Step 1 has labeled
        are shown beside them.
    group_by : panel.widgets.MultiChoice
        The homepage's Group By choice. The page offers the table's columns in it and flags the empty
        cells of the chosen ones.
    unit_of_analysis : panel.widgets.Select
        The homepage's Unit of Analysis choice. The page offers in it the table's columns that are not
        chosen in Group By and flags the empty cells of the chosen one.
    on_saved : callable, optional
        Called each time the page records the Label Groups step in the selected runs' folders: when it
        opens and after each save of the table.
    """

    def __init__(
        self,
        *,
        input_root_folder: str,
        output_root_folder: str,
        session_folders: list[str],
        selected_runs: dict[str, list[str]],
        group_by: pn.widgets.MultiChoice,
        unit_of_analysis: pn.widgets.Select,
        on_saved: Callable[[], None] | None = None,
    ) -> None:
        self.input_root_folder = input_root_folder
        self.output_root_folder = output_root_folder
        self.session_folders = session_folders
        self.on_saved = on_saved
        self.run_folders = [
            run_folder_for_run(
                session, run_name, output_root_folder=output_root_folder, input_root_folder=input_root_folder
            )
            for session, run_names in selected_runs.items()
            for run_name in run_names
        ]
        self.run_names_by_session = {
            session_key(session_path=session, input_root_folder=input_root_folder): run_names
            for session, run_names in selected_runs.items()
        }
        # The control and signal store labels of each selected run Step 1 has labeled, by session and run name.
        self.fiber_stores_by_session = {}
        for session, run_names in selected_runs.items():
            fiber_stores_by_run = {}
            for run_name in run_names:
                run_folder = run_folder_for_run(
                    session, run_name, output_root_folder=output_root_folder, input_root_folder=input_root_folder
                )
                if (Path(run_folder) / STORES_LIST_FILENAME).exists():
                    fiber_stores_by_run[run_name] = read_fiber_stores(run_folder=run_folder)
            self.fiber_stores_by_session[session_key(session_path=session, input_root_folder=input_root_folder)] = (
                fiber_stores_by_run
            )
        self.group_by = group_by
        self.unit_of_analysis = unit_of_analysis
        self.selected_sessions = [
            session_key(session_path=session, input_root_folder=input_root_folder) for session in session_folders
        ]
        self._table = update_session_table(
            input_root_folder=input_root_folder, output_root_folder=output_root_folder, session_folders=session_folders
        )
        self.setup_widgets()
        self.attach_callbacks()
        self._show_groups()
        self._record_step()

    def setup_widgets(self) -> None:
        """Build every widget on the page and store it as an instance attribute."""
        self.spreadsheet = Spreadsheet(
            table=self._grid_table(),
            read_only_columns=3,
            sizing_mode="stretch_width",
            margin=(5, 10, 4, 10),
        )
        self.legend = pn.pane.HTML(
            "", visible=False, sizing_mode="stretch_width", margin=(0, 10, 12, 10), css_classes=["small"]
        )
        self.widget = pn.Column(
            pn.pane.Markdown("## Label Groups", sizing_mode="stretch_width", styles={"margin-bottom": "0"}),
            pn.pane.HTML(_INTRODUCTION, sizing_mode="stretch_width", css_classes=["small"]),
            self.spreadsheet,
            self.legend,
            sizing_mode="stretch_width",
        )

    def attach_callbacks(self) -> None:
        """Wire the grid's edits to the table file, and the homepage's choices to the flagged cells."""
        self.spreadsheet.param.watch(self.save, "table")
        self.group_by.param.watch(self._show_groups, "value")
        self.unit_of_analysis.param.watch(self._flag_cells, "value")

    @property
    def table(self) -> pd.DataFrame:
        """The whole session table, including the rows the grid does not show."""
        return self._table

    @property
    def shown_table(self) -> pd.DataFrame:
        """The rows the grid shows, without the run names and recording sites shown beside them."""
        shown = pd.DataFrame(self.spreadsheet.table["rows"], columns=self.spreadsheet.table["headers"], dtype=str)
        return shown.drop(columns=[RUN_NAME_COLUMN, RECORDING_SITES_COLUMN])

    @property
    def user_columns(self) -> list[str]:
        """The columns the user has defined, in order."""
        return [column for column in self._table.columns if column != SESSION_COLUMN]

    def _grid_table(self) -> dict:
        """Return the grid's contents: the shown rows, with each session's run names and recording sites."""
        table = self._table[self._table[SESSION_COLUMN].isin(self.selected_sessions)].reset_index(drop=True)
        run_names = [", ".join(self.run_names_by_session.get(session, [])) for session in table[SESSION_COLUMN]]
        table.insert(1, RUN_NAME_COLUMN, run_names)
        table.insert(2, RECORDING_SITES_COLUMN, [self._recording_sites(session) for session in table[SESSION_COLUMN]])
        return {"headers": list(table.columns), "rows": table.values.tolist()}

    def save(self, *events: object) -> None:
        """Fold the grid's edit into the table, write it to the session table file and show the groups it makes."""
        previous_sessions = [session for session in self._table[SESSION_COLUMN] if session in self.selected_sessions]
        self._table = merge_shown_rows(table=self._table, shown=self.shown_table, previous_sessions=previous_sessions)
        write_session_table(output_root_folder=self.output_root_folder, table=self._table)
        logger.info("Saved the session table with %s rows.", len(self._table))
        self._show_groups()
        self._record_step()

    def _record_step(self) -> None:
        record_step_completion(folders=self.run_folders, step="label_groups")
        if self.on_saved is not None:
            self.on_saved()

    def _show_groups(self, event: object = None) -> None:
        """Offer the table's columns in Group By and Unit of Analysis and flag the chosen ones' empty cells."""
        offer_columns(choice=self.group_by, columns=[RUN_NAME_COLUMN, *self.user_columns])
        offer_unit_columns(
            choice=self.unit_of_analysis,
            columns=[column for column in self.user_columns if column not in self.group_by.value],
        )
        self._flag_cells()

    def _recording_sites(self, session: str) -> str:
        """Return the recording sites of a session's labeled runs, as the grid shows them."""
        fiber_stores = {label for stores in self.fiber_stores_by_session.get(session, {}).values() for label in stores}
        return ", ".join(sorted({recording_site_from_channel_label(label) for label in fiber_stores}))

    def _flag_cells(self, event: object = None) -> None:
        """Flag the empty cells of each Group By column and of the Unit of Analysis column.

        The recording sites of the members of any group whose members disagree on their control and signal
        stores are flagged too. The groups and the flagged cells count only the sessions selected on the homepage.
        """
        table = self.shown_table
        is_selected = table[SESSION_COLUMN].isin(self.selected_sessions)
        flagged_cells = {}
        flag_kinds = {}
        missing_rows = set()
        mixed_site_rows = set()
        for group_by in self.group_by.value:
            # Each group's members, as (row, control and signal stores) for each labeled run.
            members_by_group: dict[str, list[tuple[int, tuple[str, ...]]]] = {}
            for row, session in table.loc[is_selected, SESSION_COLUMN].items():
                fiber_stores_by_run = self.fiber_stores_by_session.get(session, {})
                if group_by == RUN_NAME_COLUMN:
                    for run_name in self.run_names_by_session.get(session, []):
                        members = members_by_group.setdefault(run_name, [])
                        if run_name in fiber_stores_by_run:
                            members.append((int(row), fiber_stores_by_run[run_name]))
                elif table.at[row, group_by] != "":
                    members = members_by_group.setdefault(table.at[row, group_by], [])
                    members.extend((int(row), stores) for stores in fiber_stores_by_run.values())
            if group_by == RUN_NAME_COLUMN:
                is_empty = table[SESSION_COLUMN].map(lambda session: not self.run_names_by_session.get(session))
            else:
                is_empty = table[group_by] == ""
            flagged_cells[group_by] = [int(row) for row in table.index[is_selected & is_empty]]
            flag_kinds[group_by] = "missing"
            missing_rows.update(flagged_cells[group_by])
            for members in members_by_group.values():
                if len({stores for _, stores in members}) > 1:
                    mixed_site_rows.update(row for row, _ in members)
        for column in [self.unit_of_analysis.value] if self.unit_of_analysis.value in table.columns else []:
            flagged_cells[column] = [int(row) for row in table.index[is_selected & (table[column] == "")]]
            flag_kinds[column] = "missing"
            missing_rows.update(flagged_cells[column])
        flagged_cells[RECORDING_SITES_COLUMN] = sorted(mixed_site_rows)
        flag_kinds[RECORDING_SITES_COLUMN] = "mixed sites"
        self.spreadsheet.param.update(flagged_cells=flagged_cells, flag_kinds=flag_kinds)
        self._show_legend(missing_count=len(missing_rows), mixed_sites_count=len(mixed_site_rows))

    def _show_legend(self, *, missing_count: int, mixed_sites_count: int) -> None:
        """Explain the flagged cells under the grid, naming only the kinds of flag it shows."""
        items = []
        if missing_count:
            sessions = "1 session needs" if missing_count == 1 else f"{missing_count} sessions need"
            items.append(_LEGEND_ITEM.format(text=f"{sessions} a value for Group Analysis", **_MISSING_SWATCH))
        if mixed_sites_count:
            sessions = "1 session is" if mixed_sites_count == 1 else f"{mixed_sites_count} sessions are"
            items.append(
                _LEGEND_ITEM.format(
                    text=f"{sessions} in groups that mix recording sites, which cannot be averaged",
                    **_MIXED_SITES_SWATCH,
                )
            )
        self.legend.object = "".join(items)
        self.legend.visible = bool(items)

    def build_template(self) -> pn.template.BootstrapTemplate:
        """Return the Panel template hosting this page."""
        template = pn.template.BootstrapTemplate(title="GuPPy — Label Groups")
        template.main.append(self.widget)
        return template
