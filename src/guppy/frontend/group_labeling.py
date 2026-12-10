"""Label Groups page: record facts about each session and choose the columns the groups are made by.

The page shows the project's session table as a spreadsheet grid, one row per session beside the columns
the user has defined. Cells are typed into, filled by dragging, cleared, copied and pasted; columns are inserted,
renamed and deleted, and rows deleted, in the grid itself. Every change is written to the CSV as it is
made. The Group by pill in a column's heading adds it to the Compare By columns, each of which makes its own
groups named by its values; the grid shows how many groups each makes and flags the selected sessions with no
value in it.
"""

import logging

import pandas as pd
import panel as pn

from .input_parameters import offer_compare_by_columns
from .spreadsheet import Spreadsheet
from ..utils.session_table import (
    RUN_NAME_COLUMN,
    SESSION_COLUMN,
    SESSION_TABLE_FILENAME,
    session_key,
    update_session_table,
    write_session_table,
)

logger = logging.getLogger(__name__)

_INTRODUCTION = (
    "Record the facts about each session that you will compare by, such as the subject, its sex, or the "
    "treatment, then click Group by in the heading of each column to make groups by. Group Analysis "
    "makes one group for each value in each chosen column; grouping by run name makes one group for each run "
    f"name selected on the homepage. The table is saved as <code>{SESSION_TABLE_FILENAME}</code> in the output root folder, "
    "where a spreadsheet program can also edit it while this page is closed."
)


class GroupLabelingPage:
    """Panel page for editing a project's session table and choosing the columns groups are made by.

    Opening the page creates the table, or adds a row for each given session folder it does not
    list yet, and writes that to disk. Every later change is written to disk as it is made.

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
        sessions and offered for grouping by run name.
    compare_by : panel.widgets.MultiChoice
        The Compare By choice the homepage's input parameters read. The page offers the table's
        columns in it.
    """

    def __init__(
        self,
        *,
        input_root_folder: str,
        output_root_folder: str,
        session_folders: list[str],
        selected_runs: dict[str, list[str]],
        compare_by: pn.widgets.MultiChoice,
    ) -> None:
        self.input_root_folder = input_root_folder
        self.output_root_folder = output_root_folder
        self.session_folders = session_folders
        self.run_names_by_session = {
            session_key(session_path=session, input_root_folder=input_root_folder): run_names
            for session, run_names in selected_runs.items()
        }
        self.compare_by = compare_by
        table = update_session_table(
            input_root_folder=input_root_folder, output_root_folder=output_root_folder, session_folders=session_folders
        )
        self.setup_widgets(table=table)
        self.attach_callbacks()
        self._show_groups()

    def setup_widgets(self, *, table: pd.DataFrame) -> None:
        """Build every widget on the page and store it as an instance attribute.

        Parameters
        ----------
        table : pandas.DataFrame
            The session table to show.
        """
        run_names = [", ".join(self.run_names_by_session.get(session, [])) for session in table[SESSION_COLUMN]]
        table.insert(1, RUN_NAME_COLUMN, run_names)
        self.spreadsheet = Spreadsheet(
            table={"headers": list(table.columns), "rows": table.values.tolist()},
            chosen_columns=list(self.compare_by.value),
            read_only_columns=2,
            sizing_mode="stretch_width",
            margin=(5, 10, 12, 10),
        )
        self.widget = pn.Column(
            pn.pane.Markdown("## Label Groups", sizing_mode="stretch_width", styles={"margin-bottom": "0"}),
            pn.pane.HTML(_INTRODUCTION, sizing_mode="stretch_width", css_classes=["small"]),
            self.spreadsheet,
            sizing_mode="stretch_width",
        )

    def attach_callbacks(self) -> None:
        """Wire the grid's edits and its chosen columns to the table file and the Compare By choice."""
        self.spreadsheet.param.watch(self.save, "table")
        self.spreadsheet.param.watch(self._on_columns_chosen, "chosen_columns")
        self.compare_by.param.watch(self._mark_chosen_columns, "value")

    @property
    def table(self) -> pd.DataFrame:
        """The session table as currently shown, without the run names shown beside it."""
        shown = pd.DataFrame(self.spreadsheet.table["rows"], columns=self.spreadsheet.table["headers"], dtype=str)
        return shown.drop(columns=RUN_NAME_COLUMN)

    @property
    def user_columns(self) -> list[str]:
        """The columns the user has defined, in order."""
        return [column for column in self.table.columns if column != SESSION_COLUMN]

    def save(self, *events: object) -> None:
        """Write the table to the project's session table file and show the groups it now makes."""
        write_session_table(output_root_folder=self.output_root_folder, table=self.table)
        logger.info("Saved the session table with %s rows.", len(self.table))
        self._show_groups()

    def _show_groups(self) -> None:
        """Offer the table's columns in Compare By and mark the chosen ones in the grid."""
        offer_compare_by_columns(compare_by=self.compare_by, columns=[RUN_NAME_COLUMN, *self.user_columns])
        self._mark_chosen_columns()

    def _on_columns_chosen(self, event: object) -> None:
        self.compare_by.value = list(self.spreadsheet.chosen_columns)

    def _mark_chosen_columns(self, event: object = None) -> None:
        """Show each Compare By column in the grid with its number of groups, flagging its empty cells.

        The groups and the flagged cells count only the sessions selected on the homepage.
        """
        table = self.table
        selected_sessions = {
            session_key(session_path=session, input_root_folder=self.input_root_folder)
            for session in self.session_folders
        }
        is_selected = table[SESSION_COLUMN].isin(selected_sessions)
        notes = {}
        flagged_cells = {}
        for compare_by in self.compare_by.value:
            if compare_by == RUN_NAME_COLUMN:
                run_names = table[SESSION_COLUMN].map(lambda session: self.run_names_by_session.get(session, []))
                is_empty = run_names.map(len) == 0
                group_count = len({run_name for names in run_names[is_selected] for run_name in names})
            else:
                is_empty = table[compare_by] == ""
                group_count = table.loc[is_selected & ~is_empty, compare_by].nunique()
            notes[compare_by] = f"{group_count} group" if group_count == 1 else f"{group_count} groups"
            flagged_cells[compare_by] = [int(row) for row in table.index[is_selected & is_empty]]
        self.spreadsheet.param.update(
            chosen_columns=list(self.compare_by.value), column_notes=notes, flagged_cells=flagged_cells
        )

    def build_template(self) -> pn.template.BootstrapTemplate:
        """Return the Panel template hosting this page."""
        template = pn.template.BootstrapTemplate(title="GuPPy — Label Groups")
        template.main.append(self.widget)
        return template
