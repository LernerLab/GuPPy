"""Session Table page: view and edit the project's session table.

The page shows the table as a spreadsheet grid, one row per session of the project beside the columns the
user has defined. Cells are selected in ranges, typed into, cleared, copied and pasted; columns are added
and removed by name; rows are deleted one at a time. Every change is written to the CSV as it is made.
"""

import logging
from collections.abc import Callable

import pandas as pd
import panel as pn
from panel.io.model import JSCode
from panel.models.tabulator import CellClickEvent, TableEditEvent

from .input_parameters import SECTION_STYLES
from ..utils.session_table import (
    SESSION_COLUMN,
    SESSION_TABLE_FILENAME,
    update_session_table,
    write_session_table,
)

logger = logging.getLogger(__name__)

_INTRODUCTION = (
    "Record the facts about each session that you will compare or average by, such as the subject, its "
    f"sex, or the condition. The table is saved as <code>{SESSION_TABLE_FILENAME}</code> in the output root "
    "folder, where a spreadsheet program can also edit it; close this page while editing it there, and reopen "
    "it afterwards."
)

_DELETE_ROW_BUTTON = "delete"

# Tabulator's own range paste updates whole rows at once, which Panel does not send back to Python.
# This action writes each pasted cell through cell.setValue, the single-cell edit Panel does send, skips
# columns without an editor (the session column and the delete button), and repeats the pasted rows to
# fill a selection taller than them, so one value pasted into a column selection fills it.
_PASTE_INTO_RANGE = JSCode(
    """function(data) {
  const range = this.table.modules.selectRange.activeRange
  if (!range) { return [] }
  const bounds = range.getBounds()
  const rows = this.table.rowManager.activeRows
  const startRow = rows.indexOf(bounds.start.row)
  const singleCell = bounds.start === bounds.end
  const rowCount = singleCell ? data.length : rows.indexOf(bounds.end.row) - startRow + 1
  const pasted = rows.slice(startRow, startRow + rowCount)
  pasted.forEach((row, i) => {
    for (const [field, value] of Object.entries(data[i % data.length])) {
      const cell = row.getCell(field)
      if (cell && cell.column.definition.editor) { cell.getComponent().setValue(value) }
    }
  })
  return pasted
}"""
)

_SPREADSHEET_CONFIGURATION = {
    "selectableRange": True,
    "selectableRangeColumns": True,
    "selectableRangeRows": True,
    "selectableRangeClearCells": True,
    "selectableRangeClearCellsValue": "",
    "editTriggerEvent": "dblclick",
    "clipboard": True,
    "clipboardCopyStyled": False,
    "clipboardCopyConfig": {"rowHeaders": False, "columnHeaders": False},
    "clipboardCopyRowRange": "range",
    "clipboardPasteParser": "range",
    "clipboardPasteAction": _PASTE_INTO_RANGE,
    "rowHeader": {
        "formatter": "rownum",
        "headerSort": False,
        "resizable": False,
        "frozen": True,
        "hozAlign": "center",
        "width": 40,
    },
    "columnDefaults": {"headerSort": False},
}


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


class SessionTablePage:
    """Panel page for viewing and editing a project's session table.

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
    on_saved : callable, optional
        Called with no arguments each time the table is saved.
    """

    def __init__(
        self,
        *,
        input_root_folder: str,
        output_root_folder: str,
        session_folders: list[str],
        on_saved: Callable[[], None] | None = None,
    ) -> None:
        self.output_root_folder = output_root_folder
        self.on_saved = on_saved
        table = update_session_table(
            input_root_folder=input_root_folder, output_root_folder=output_root_folder, session_folders=session_folders
        )
        self.setup_widgets(table=table)
        self.attach_callbacks()

    def setup_widgets(self, *, table: pd.DataFrame) -> None:
        """Build every widget on the page and store it as an instance attribute.

        Parameters
        ----------
        table : pandas.DataFrame
            The session table to show.
        """
        self.table_widget = pn.widgets.Tabulator(
            table,
            show_index=False,
            selectable=False,
            sortable=False,
            editors={SESSION_COLUMN: None},
            buttons={_DELETE_ROW_BUTTON: '<i class="fa fa-trash" title="Delete this row"></i>'},
            frozen_columns=[SESSION_COLUMN],
            configuration=_SPREADSHEET_CONFIGURATION,
            layout="fit_data_fill",
            sizing_mode="stretch_width",
            max_height=600,
        )

        self.new_column_name = pn.widgets.TextInput(name="New Column", placeholder="e.g. subject", width=200)
        self.add_column_button = pn.widgets.Button(
            name="Add Column", button_type="primary", icon="plus", width=200, align="end"
        )
        self.remove_column_select = pn.widgets.Select(name="Column", options=self.user_columns, width=200)
        self.remove_column_button = pn.widgets.Button(
            name="Remove Column",
            button_type="primary",
            button_style="outline",
            icon="trash",
            width=200,
            align="end",
            description="Removes the chosen column and everything entered in it.",
        )

        sessions_section = _section(
            title="Sessions",
            note=(
                "One row for each session selected on the homepage, named by its path below the input root folder. "
                "Click or drag to select cells, double-click or press Enter to edit one, and paste from a "
                "spreadsheet; pasting one value into a selection fills it. Delete clears the selected cells, and "
                "the trash icon deletes a row. Every change is saved as you make it."
            ),
            contents=[self.table_widget],
        )
        columns_section = _section(
            title="Columns",
            note="Add a column for each fact you want to record. The session column cannot be removed.",
            contents=[
                pn.FlexBox(
                    pn.Row(self.new_column_name, self.add_column_button),
                    pn.Row(self.remove_column_select, self.remove_column_button),
                    justify_content="flex-start",
                    align_items="flex-end",
                    sizing_mode="stretch_width",
                )
            ],
        )
        self.widget = pn.Column(
            pn.pane.Markdown("## Session Table", sizing_mode="stretch_width", styles={"margin-bottom": "0"}),
            pn.pane.HTML(_INTRODUCTION, sizing_mode="stretch_width", css_classes=["small"]),
            sessions_section,
            columns_section,
            sizing_mode="stretch_width",
        )

    def attach_callbacks(self) -> None:
        """Wire the grid's edits and clicks, and each button, to their handlers."""
        self.table_widget.on_edit(self.on_cell_edited)
        self.table_widget.on_click(self.on_cell_clicked)
        self.add_column_button.on_click(self._notify_errors(self.add_column_from_widgets))
        self.remove_column_button.on_click(self._notify_errors(self.remove_column_from_widgets))

    @property
    def table(self) -> pd.DataFrame:
        """The table as currently shown."""
        return self.table_widget.value

    @property
    def user_columns(self) -> list[str]:
        """The columns the user has defined, in order."""
        return [column for column in self.table.columns if column != SESSION_COLUMN]

    def _show_and_save(self, table: pd.DataFrame) -> None:
        self.table_widget.value = table.reset_index(drop=True)
        self.remove_column_select.options = self.user_columns
        if self.remove_column_select.value not in self.user_columns:
            self.remove_column_select.value = self.user_columns[0] if self.user_columns else None
        self.save()

    def on_cell_edited(self, event: TableEditEvent) -> None:
        """Save a cell edit from the grid, or undo it if it changed the session column.

        Parameters
        ----------
        event : panel.models.tabulator.TableEditEvent
            The edit: its column, row, and the value it replaced.
        """
        # Clearing a range with Delete ignores which columns are editable.
        if event.column == SESSION_COLUMN:
            self.table_widget.patch({SESSION_COLUMN: [(event.row, event.old)]})
            return
        self.save()

    def on_cell_clicked(self, event: CellClickEvent) -> None:
        """Delete the row whose trash icon was clicked.

        Parameters
        ----------
        event : panel.models.tabulator.CellClickEvent
            The click: its column and row.
        """
        if event.column == _DELETE_ROW_BUTTON:
            self.delete_row(row=event.row)

    def add_column(self, *, name: str) -> None:
        """Add an empty column to the table.

        Parameters
        ----------
        name : str
            The new column's name.

        Raises
        ------
        ValueError
            If ``name`` is blank or the table already has that column.
        """
        name = name.strip()
        if not name:
            raise ValueError("Type a name for the new column before adding it.")
        if name in self.table.columns:
            raise ValueError(f"The session table already has a column named {name!r}. Pick another name.")
        table = self.table.copy()
        table[name] = ""
        self._show_and_save(table)

    def add_column_from_widgets(self) -> None:
        """Add the column named in the New Column field."""
        self.add_column(name=self.new_column_name.value)
        self.new_column_name.value = ""

    def remove_column(self, *, name: str) -> None:
        """Remove a user column, and everything in it, from the table.

        Parameters
        ----------
        name : str
            The column to remove. The ``session`` column cannot be removed.
        """
        self._show_and_save(self.table.drop(columns=[name]))

    def remove_column_from_widgets(self) -> None:
        """Remove the column picked beside the Remove Column button."""
        if self.remove_column_select.value is None:
            raise ValueError("The session table has no column to remove. Only added columns can be removed.")
        self.remove_column(name=self.remove_column_select.value)

    def delete_row(self, *, row: int) -> None:
        """Remove one row, and everything entered in it, from the table.

        Parameters
        ----------
        row : int
            Position of the row in the table.
        """
        self._show_and_save(self.table.drop(index=row))

    def save(self) -> None:
        """Write the table to the project's session table file."""
        write_session_table(output_root_folder=self.output_root_folder, table=self.table)
        logger.info("Saved the session table with %s rows.", len(self.table))
        if self.on_saved is not None:
            self.on_saved()

    def _notify_errors(self, handler: Callable[[], None]) -> Callable[[object], None]:
        # Button handlers run outside the homepage's error reporting, so a rejected edit is shown here.
        def onclick(event: object = None) -> None:
            try:
                handler()
            except ValueError as error:
                logger.error(str(error))
                if pn.state.notifications is not None:
                    pn.state.notifications.error(str(error), duration=0)

        return onclick

    def build_template(self) -> pn.template.BootstrapTemplate:
        """Return the Panel template hosting this page."""
        template = pn.template.BootstrapTemplate(title="GuPPy — Session Table")
        template.main.append(self.widget)
        return template
