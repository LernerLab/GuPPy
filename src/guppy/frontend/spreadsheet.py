"""A spreadsheet grid of text cells, drawn with jspreadsheet CE."""

from typing import ClassVar

import param
from panel.custom import JSComponent


class Spreadsheet(JSComponent):
    """Spreadsheet grid over a table of strings, with Sheets-style editing.

    Typing into a selected cell replaces it, Enter commits and moves down, dragging the corner of a
    selection fills it, and ranges can be copied, pasted and cleared. The right-click menu deletes rows
    and inserts, renames and deletes columns; a column is named by typing into its heading, which is
    also opened by double-clicking it. Every change in the browser updates ``table``; setting ``table``
    from Python redraws the grid.

    Parameters
    ----------
    table : dict
        The grid's contents: ``"headers"``, the column names in order, and ``"rows"``, one list of
        cell values per row in the order of the headers.
    read_only_columns : int
        How many leading columns are read-only and kept from being renamed, deleted or preceded by a
        new column. The first column stays in place while the grid scrolls sideways.
    read_only_width : int
        Width of each read-only column, in pixels.
    table_height : int
        Height of the scrolling grid, in pixels.
    """

    table = param.Dict(default={"headers": [], "rows": []})
    read_only_columns = param.Integer(default=0, bounds=(0, None))
    read_only_width = param.Integer(default=280, bounds=(1, None))
    table_height = param.Integer(default=500, bounds=(1, None))

    _esm = "spreadsheet_assets/spreadsheet.js"
    _bundle = "spreadsheet_assets/spreadsheet.bundle.js"
    _importmap: ClassVar[dict[str, dict[str, str]]] = {
        "imports": {
            "jspreadsheet-ce": "https://cdn.jsdelivr.net/npm/jspreadsheet-ce@5.0.4/+esm",
            "jsuites": "https://cdn.jsdelivr.net/npm/jsuites@5.13.5/+esm",
        }
    }
    _stylesheets: ClassVar[list[str]] = [
        "spreadsheet_assets/jspreadsheet.css",
        "spreadsheet_assets/jsuites.css",
        "spreadsheet_assets/spreadsheet.css",
    ]

    def add_column(self) -> None:
        """Add an empty last column in the browser and open its heading for its name."""
        self._send_msg({"type": "add_column"})
