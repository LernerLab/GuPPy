"""A spreadsheet grid of text cells, drawn with jspreadsheet CE."""

from typing import ClassVar

import param
from panel.custom import JSComponent


class Spreadsheet(JSComponent):
    """Spreadsheet grid over a table of strings, with Sheets-style editing.

    Typing into a selected cell replaces it, Enter commits and moves down, dragging the corner of a
    selection fills it, and ranges can be copied, pasted and cleared. Rows are deleted from the
    right-click menu. Every edit in the browser updates ``rows``; setting ``headers`` or ``rows``
    from Python redraws the grid.

    Parameters
    ----------
    headers : list of str
        Column headings, in order.
    rows : list of list of str
        Cell values, one list per row, in the order of ``headers``.
    read_only_columns : int
        How many leading columns are read-only and frozen in place while scrolling sideways.
    table_height : int
        Height of the scrolling grid, in pixels.
    """

    headers = param.List(default=[], item_type=str)
    rows = param.List(default=[])
    read_only_columns = param.Integer(default=0, bounds=(0, None))
    table_height = param.Integer(default=500, bounds=(1, None))

    _esm = "spreadsheet_assets/spreadsheet.js"
    _bundle = "spreadsheet_assets/spreadsheet.bundle.js"
    _importmap: ClassVar[dict[str, dict[str, str]]] = {
        "imports": {
            "jspreadsheet-ce": "https://cdn.jsdelivr.net/npm/jspreadsheet-ce@5.0.4/+esm",
            "jsuites": "https://cdn.jsdelivr.net/npm/jsuites@5.13.5/+esm",
        }
    }
    _stylesheets: ClassVar[list[str]] = ["spreadsheet_assets/jspreadsheet.css", "spreadsheet_assets/jsuites.css"]
