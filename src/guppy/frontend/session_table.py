"""Session Table page: view and edit the project's session table.

The page lists one row per session of the project, beside the columns the user has defined. Cells are edited in place, columns are added and removed by name, and a value
can be filled into every checked row at once. Nothing reaches the CSV until Save.
"""

import logging
from collections.abc import Callable

import pandas as pd
import panel as pn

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
    "folder, where a spreadsheet program can also edit it; reopen this page after editing it there."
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


class SessionTablePage:
    """Panel page for viewing and editing a project's session table.

    Opening the page creates the table, or adds a row for each given session folder it does not
    list yet, and writes that to disk. Every other change waits for Save.

    Parameters
    ----------
    input_root_folder : str
        The project's input root folder.
    output_root_folder : str
        The project's output root folder, which holds the table.
    session_folders : list of str
        The session folders selected on the homepage.
    on_saved : callable, optional
        Called with no arguments after the table is saved.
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
            selectable="checkbox",
            editors={SESSION_COLUMN: None},
            frozen_columns=[SESSION_COLUMN],
            layout="fit_data_stretch",
            sizing_mode="stretch_width",
            max_height=600,
        )
        self.fill_column_select = pn.widgets.Select(name="Column", options=self.user_columns, width=200)
        self.fill_value = pn.widgets.TextInput(name="Value", placeholder="e.g. mouse1", width=200)
        self.fill_button = pn.widgets.Button(
            name="Fill Checked Rows",
            button_type="primary",
            icon="pencil",
            width=200,
            align="end",
            description="Writes Value into the chosen column of every checked row.",
        )
        self.delete_rows_button = pn.widgets.Button(
            name="Delete Checked Rows",
            button_type="primary",
            button_style="outline",
            icon="trash",
            width=200,
            align="end",
            description="Removes every checked row and everything entered in it.",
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

        self.save_button = pn.widgets.Button(
            name="Save",
            button_type="primary",
            icon="device-floppy",
            width=200,
            description=f"Writes the table to {SESSION_TABLE_FILENAME} in the output root folder.",
        )

        sessions_section = _section(
            title="Sessions",
            note=(
                "One row for each session selected on the homepage when this page was opened, named by its path "
                "below the input root folder. Click a cell to edit it, or check rows to fill or delete them together."
            ),
            contents=[
                self.table_widget,
                pn.FlexBox(
                    pn.Row(self.fill_column_select, self.fill_value, self.fill_button),
                    pn.Row(self.delete_rows_button),
                    justify_content="flex-start",
                    align_items="flex-end",
                    sizing_mode="stretch_width",
                ),
            ],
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
        save_section = _section(
            title="Save",
            note="Nothing changed on this page reaches the file until you save.",
            contents=[self.save_button],
        )
        self.widget = pn.Column(
            pn.pane.Markdown("## Session Table", sizing_mode="stretch_width", styles={"margin-bottom": "0"}),
            pn.pane.HTML(_INTRODUCTION, sizing_mode="stretch_width", css_classes=["small"]),
            sessions_section,
            columns_section,
            save_section,
            sizing_mode="stretch_width",
        )

    def attach_callbacks(self) -> None:
        """Wire each button to its handler."""
        self.add_column_button.on_click(self._notify_errors(self.add_column_from_widgets))
        self.remove_column_button.on_click(self._notify_errors(self.remove_column_from_widgets))
        self.fill_button.on_click(self._notify_errors(self.fill_checked_rows))
        self.delete_rows_button.on_click(self._notify_errors(self.delete_checked_rows))
        self.save_button.on_click(self._notify_errors(self.save))

    @property
    def table(self) -> pd.DataFrame:
        """The table as currently shown, including unsaved edits."""
        return self.table_widget.value

    @property
    def user_columns(self) -> list[str]:
        """The columns the user has defined, in order."""
        return [column for column in self.table.columns if column != SESSION_COLUMN]

    def _show_table(self, table: pd.DataFrame) -> None:
        self.table_widget.value = table.reset_index(drop=True)
        for select in (self.remove_column_select, self.fill_column_select):
            select.options = self.user_columns
            if select.value not in self.user_columns:
                select.value = self.user_columns[0] if self.user_columns else None

    def add_column(self, *, name: str) -> None:
        """Add an empty column to the shown table.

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
        self._show_table(table)

    def add_column_from_widgets(self) -> None:
        """Add the column named in the New Column field."""
        self.add_column(name=self.new_column_name.value)
        self.new_column_name.value = ""

    def remove_column(self, *, name: str) -> None:
        """Remove a user column, and everything in it, from the shown table.

        Parameters
        ----------
        name : str
            The column to remove. The ``session`` column cannot be removed.
        """
        self._show_table(self.table.drop(columns=[name]))

    def remove_column_from_widgets(self) -> None:
        """Remove the column picked beside the Remove Column button."""
        if self.remove_column_select.value is None:
            raise ValueError("The session table has no column to remove. Only added columns can be removed.")
        self.remove_column(name=self.remove_column_select.value)

    def fill_checked_rows(self) -> None:
        """Write the Value field into the chosen column of every checked row.

        Raises
        ------
        ValueError
            If no column is chosen or no row is checked.
        """
        column = self.fill_column_select.value
        if column is None:
            raise ValueError("Add a column before filling rows.")
        rows = list(self.table_widget.selection)
        if not rows:
            raise ValueError("Check the rows to fill first, using the boxes at the left of the table.")
        table = self.table.copy()
        table.loc[rows, column] = self.fill_value.value
        self._show_table(table)
        self.table_widget.selection = rows

    def delete_checked_rows(self) -> None:
        """Remove every checked row, and everything entered in it, from the shown table.

        Raises
        ------
        ValueError
            If no row is checked.
        """
        rows = list(self.table_widget.selection)
        if not rows:
            raise ValueError("Check the rows to delete first, using the boxes at the left of the table.")
        self.table_widget.selection = []
        self._show_table(self.table.drop(index=rows))

    def save(self) -> None:
        """Write the shown table to the project's session table file."""
        write_session_table(output_root_folder=self.output_root_folder, table=self.table)
        logger.info("Saved the session table with %s rows.", len(self.table))
        if self.on_saved is not None:
            self.on_saved()
        if pn.state.notifications is not None:
            pn.state.notifications.success("Session table saved.", duration=4000)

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
