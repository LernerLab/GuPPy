import jspreadsheet from "jspreadsheet-ce"

// The right-click menu offers only what the page supports: copying, pasting, and deleting rows.
// Columns are added and removed through the page's own controls, which check the names.
const MENU_ITEMS = new Set(["Copy", "Paste", "Delete selected rows"])

export function render({ model, el }) {
  const container = document.createElement("div")
  el.appendChild(container)
  let worksheet = null
  let sent = null

  function snapshot() {
    return JSON.stringify([model.headers, model.rows])
  }

  function sendRows() {
    const rows = worksheet.getData().map((row) => row.map((value) => (value == null ? "" : String(value))))
    sent = JSON.stringify([model.headers, rows])
    model.rows = rows
  }

  function build() {
    if (container.spreadsheet) {
      jspreadsheet.destroy(container)
    }
    container.replaceChildren()
    sent = snapshot()
    const columns = model.headers.map((title, index) => ({
      title: title,
      type: "text",
      width: index === 0 ? 260 : 140,
      readOnly: index < model.read_only_columns,
    }))
    worksheet = jspreadsheet(container, {
      // Panel draws the component inside a shadow root, so the grid listens for events there.
      root: el.getRootNode(),
      contextMenu: (instance, column, row, event, items) =>
        // Separators have no title, and Copy and Paste are titled "Copy..." and "Paste...".
        items.filter((item) => MENU_ITEMS.has((item.title || "").replace(/\.+$/, ""))),
      worksheets: [
        {
          // A copy: the grid edits its data in place, and the model only syncs a value that differs from its own.
          data: model.rows.map((row) => row.slice()),
          columns: columns,
          freezeColumns: model.read_only_columns,
          tableOverflow: true,
          tableHeight: `${model.table_height}px`,
          tableWidth: "100%",
          allowInsertRow: false,
          allowManualInsertRow: false,
          allowInsertColumn: false,
          allowManualInsertColumn: false,
          allowRenameColumn: false,
          allowDeleteColumn: false,
          allowDeleteRow: true,
          columnSorting: false,
          columnDrag: false,
          rowDrag: false,
          minSpareCols: 0,
          minSpareRows: 0,
        },
      ],
      onafterchanges: sendRows,
      ondeleterow: sendRows,
    })[0]
  }

  build()
  model.on(["headers", "rows"], () => {
    if (snapshot() !== sent) {
      build()
    }
  })
}
