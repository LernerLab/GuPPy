"""A spreadsheet grid of text cells, drawn with jspreadsheet CE."""

from typing import ClassVar

import param
from panel.custom import JSComponent


class Spreadsheet(JSComponent):
    """Spreadsheet grid over a table of strings, with Sheets-style editing.

    Typing into a selected cell replaces it, Enter or F2 opens it, dragging the corner of a selection
    fills it, and ranges can be copied, pasted and cleared. The right-click menu deletes rows
    and inserts, renames and deletes columns; a column is named by typing into its heading, which is
    also opened by double-clicking it. Every change in the browser updates ``table``; setting ``table``
    from Python redraws the grid. The grid fills its width and the rest of the window's height, scrolling
    when the table is larger.

    Parameters
    ----------
    table : dict
        The grid's contents: ``"headers"``, the column names in order, and ``"rows"``, one list of
        cell values per row in the order of the headers.
    read_only_columns : int
        How many leading columns are read-only and kept from being renamed, deleted or preceded by a
        new column. The first column stays in place while the grid scrolls sideways.
    first_column_width : int
        Width of the first column, in pixels.
    flagged_cells : dict of str to list of int
        For each column, the positions of the rows whose cell in it is marked.
    flag_kinds : dict of str to str
        For each column in ``flagged_cells``, what its marks mean, which sets their color and hover text:
        ``"missing"`` for a cell Group Analysis needs a value in, ``"mixed sites"`` for a session in a group
        whose members record from different sites.
    """

    table = param.Dict(default={"headers": [], "rows": []})
    read_only_columns = param.Integer(default=0, bounds=(0, None))
    first_column_width = param.Integer(default=280, bounds=(1, None))
    flagged_cells = param.Dict(default={})
    flag_kinds = param.Dict(default={})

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
