"""Label Groups page: record facts about each session and choose the column the groups are made by.

The page shows the project's session table as a spreadsheet grid, one row per session beside the columns
the user has defined. Cells are typed into, filled by dragging, cleared, copied and pasted; columns are inserted,
renamed and deleted, and rows deleted, in the grid itself. Every change is written to the CSV as it is
made. Below the table, the Compare By choice picks the column whose values name the groups, and a preview
lists the groups the selected sessions make.
"""

import logging

import pandas as pd
import panel as pn

from .input_parameters import SECTION_STYLES, offer_compare_by_columns
from .spreadsheet import Spreadsheet
from ..utils.group_definitions import session_values
from ..utils.session_table import (
    SESSION_COLUMN,
    SESSION_TABLE_FILENAME,
    session_key,
    update_session_table,
    write_session_table,
)

logger = logging.getLogger(__name__)

_INTRODUCTION = (
    "Record the facts about each session that you will compare by, such as the subject, its sex, or the "
    "treatment, then choose the column the groups are made by. Group Analysis makes one group for each value "
    f"in that column. The table is saved as <code>{SESSION_TABLE_FILENAME}</code> in the output root folder, "
    "where a spreadsheet program can also edit it; close this page while editing it there, and reopen it "
    "afterwards."
)


def _section(*, title: str, note: str, contents: list) -> pn.WidgetBox:
    """Build one white section of the page, headed by its title and a one-line note.

    Parameters
    ----------
    title : str
        Heading for the section.
    note : str
        What the section is for, set small under the heading.
    contents : list
        Panel objects laid out under the note, in order.

    Returns
    -------
    panel.WidgetBox
        The section, stretched to the width of the page.
    """
    heading = pn.pane.Markdown(f"### {title}", sizing_mode="stretch_width", styles={"margin-bottom": "0"})
    note_pane = pn.pane.Markdown(note, sizing_mode="stretch_width", styles={"margin-top": "0"}, css_classes=["small"])
    return pn.WidgetBox(heading, note_pane, *contents, sizing_mode="stretch_width", styles=SECTION_STYLES)


class GroupLabelingPage:
    """Panel page for editing a project's session table and choosing the column groups are made by.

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
    compare_by : panel.widgets.Select
        The Compare By choice the homepage's input parameters read. The page offers the table's
        columns in it.
    """

    def __init__(
        self,
        *,
        input_root_folder: str,
        output_root_folder: str,
        session_folders: list[str],
        compare_by: pn.widgets.Select,
    ) -> None:
        self.input_root_folder = input_root_folder
        self.output_root_folder = output_root_folder
        self.session_folders = session_folders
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
        self.spreadsheet = Spreadsheet(
            table={"headers": list(table.columns), "rows": table.values.tolist()},
            read_only_columns=1,
            table_height=480,
            sizing_mode="stretch_width",
        )
        self.add_column_button = pn.widgets.Button(
            name="Add Column",
            button_type="primary",
            button_style="outline",
            icon="plus",
            width=160,
            description="Adds a column at the end of the table; type its name into its heading.",
        )

        sessions_section = _section(
            title="Sessions",
            note=(
                "One row for each session selected on the homepage, named by its path below the input root folder. "
                "Add a column for each fact you want to record, then select a cell and type to fill it; Enter moves "
                "down. Drag the small square at the corner of a selection to copy its value into the cells you drag "
                "over, or paste from another spreadsheet. Right-click a heading to insert, rename or delete a column, "
                "or a row to delete it. Every change is saved as you make it."
            ),
            contents=[self.add_column_button, self.spreadsheet],
        )
        self.groups_preview = pn.pane.Markdown("", sizing_mode="stretch_width")
        groups_section = _section(
            title="Groups",
            note=(
                "Read by Group Analysis and Step 5. The selected sessions that share a value in the chosen column "
                "form one group, named after the value, with each session's selected run as a member."
            ),
            contents=[self.compare_by, self.groups_preview],
        )
        self.widget = pn.Column(
            pn.pane.Markdown("## Label Groups", sizing_mode="stretch_width", styles={"margin-bottom": "0"}),
            pn.pane.HTML(_INTRODUCTION, sizing_mode="stretch_width", css_classes=["small"]),
            sessions_section,
            groups_section,
            sizing_mode="stretch_width",
        )

    def attach_callbacks(self) -> None:
        """Wire the grid's edits and the Add Column button to their handlers."""
        self.spreadsheet.param.watch(self.save, "table")
        self.add_column_button.on_click(lambda event: self.spreadsheet.add_column())
        self.compare_by.param.watch(self._show_groups_preview, "value")

    @property
    def table(self) -> pd.DataFrame:
        """The table as currently shown."""
        return pd.DataFrame(self.spreadsheet.table["rows"], columns=self.spreadsheet.table["headers"], dtype=str)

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
        """Offer the table's columns in Compare By and preview the groups the chosen one makes."""
        offer_compare_by_columns(compare_by=self.compare_by, columns=self.user_columns)
        self._show_groups_preview()

    def _show_groups_preview(self, event: object = None) -> None:
        """Describe the groups Group Analysis would make from the selected sessions."""
        compare_by = self.compare_by.value
        if not compare_by:
            self.groups_preview.object = "Choose a column to see the groups it makes."
            return
        values = session_values(
            session_folders=self.session_folders,
            compare_by=compare_by,
            input_root_folder=self.input_root_folder,
            output_root_folder=self.output_root_folder,
        )
        session_counts: dict[str, int] = {}
        for value in values.values():
            if value:
                session_counts[value] = session_counts.get(value, 0) + 1
        lines = [f"{len(session_counts)} group(s) from the {len(self.session_folders)} selected session(s):", ""]
        lines += [
            f"- {value}: {session_counts[value]} session(s)" for value in sorted(session_counts, key=str.casefold)
        ]
        unvalued = [
            session_key(session_path=session, input_root_folder=self.input_root_folder)
            for session, value in values.items()
            if not value
        ]
        if unvalued:
            lines += [
                "",
                f"These selected sessions have no {compare_by!r} value, so Group Analysis will stop until they get "
                f"one or are deselected: {', '.join(unvalued)}",
            ]
        self.groups_preview.object = "\n".join(lines)

    def build_template(self) -> pn.template.BootstrapTemplate:
        """Return the Panel template hosting this page."""
        template = pn.template.BootstrapTemplate(title="GuPPy — Label Groups")
        template.main.append(self.widget)
        return template
