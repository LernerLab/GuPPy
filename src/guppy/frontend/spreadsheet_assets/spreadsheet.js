import jspreadsheet from "jspreadsheet-ce"

// The right-click menu offers copying, pasting, deleting rows, and inserting, renaming and deleting columns.
const MENU_ITEMS = new Set([
  "Copy",
  "Paste",
  "Delete selected rows",
  "Insert a new column before",
  "Insert a new column after",
  "Delete selected columns",
  "Rename this column",
])
const COLUMN_WIDTH = 160

export function render({ model, el }) {
  const container = document.createElement("div")
  container.className = "guppy-spreadsheet"
  el.appendChild(container)
  const root = el.getRootNode()
  let worksheet = null
  let sent = null
  let naming = false

  function snapshot() {
    return JSON.stringify(model.table)
  }

  function sendTable() {
    if (naming) {
      return
    }
    const table = {
      headers: worksheet.getHeaders(true),
      rows: worksheet.getData().map((row) => row.map((value) => (value == null ? "" : String(value)))),
    }
    sent = JSON.stringify(table)
    model.table = table
  }

  function isFixed(column) {
    return column !== null && Number(column) < model.read_only_columns
  }

  // Types a column's name into its heading. A new column whose naming is cancelled is removed again.
  function nameColumn(column, isNew) {
    const heading = worksheet.headers[column]
    const old = worksheet.getHeader(column)
    const others = worksheet.getHeaders(true).filter((_, index) => index !== Number(column))
    const input = document.createElement("input")
    input.className = "guppy-heading-input"
    input.placeholder = "Column name"
    input.value = isNew ? "" : old
    const problem = document.createElement("div")
    problem.className = "guppy-heading-problem"
    heading.replaceChildren(input)
    container.appendChild(problem)
    naming = true
    let finished = false

    function finish(commit) {
      if (finished) {
        return
      }
      const name = input.value.trim()
      if (commit) {
        const message = !name ? "Type a name for the column." : others.includes(name) ? `"${name}" is already a column.` : ""
        if (message) {
          showProblem(message)
          input.classList.add("invalid")
          input.focus()
          return
        }
      }
      finished = true
      naming = false
      problem.remove()
      heading.replaceChildren(document.createTextNode(old))
      if (commit && (isNew || name !== old)) {
        worksheet.setHeader(column, name)
      } else if (!commit && isNew) {
        worksheet.deleteColumn(column)
      }
    }

    input.addEventListener("keydown", (event) => {
      event.stopPropagation()
      if (event.key === "Enter") {
        finish(true)
      } else if (event.key === "Escape") {
        finish(false)
      }
    })
    // The message sits under the heading, kept inside the grid when the heading is at its right edge.
    function showProblem(message) {
      problem.textContent = message
      const bounds = container.getBoundingClientRect()
      const anchor = input.getBoundingClientRect()
      const left = Math.min(anchor.left - bounds.left, bounds.width - problem.offsetWidth - 8)
      problem.style.left = `${Math.max(left, 0)}px`
      problem.style.top = `${anchor.bottom - bounds.top + 4}px`
    }

    input.addEventListener("input", () => {
      problem.textContent = ""
      input.classList.remove("invalid")
    })
    input.addEventListener("mousedown", (event) => event.stopPropagation())
    input.addEventListener("blur", () => setTimeout(() => finish(!input.classList.contains("invalid")), 0))
    input.focus()
    input.select()
  }

  function menu(instance, column, row, event, items) {
    return items
      .filter((item) => MENU_ITEMS.has((item.title || "").replace(/\.+$/, "")))
      .filter((item) => !(isFixed(column) && /column/.test(item.title) && item.title !== "Insert a new column after"))
      .map((item) => (item.title === "Rename this column" ? { ...item, onclick: () => nameColumn(column, false) } : item))
  }

  function build() {
    if (container.spreadsheet) {
      jspreadsheet.destroy(container)
    }
    container.replaceChildren()
    sent = snapshot()
    const { headers, rows } = model.table
    worksheet = jspreadsheet(container, {
      // Panel draws the component inside a shadow root, so the grid listens for events there.
      root: root,
      contextMenu: menu,
      worksheets: [
        {
          // A copy: the grid edits its data in place, and the model only syncs a value that differs from its own.
          data: rows.map((row) => row.slice()),
          columns: headers.map((title, index) => ({
            title: title,
            type: "text",
            align: "left",
            width: index < model.read_only_columns ? model.read_only_width : COLUMN_WIDTH,
            readOnly: index < model.read_only_columns,
          })),
          tableOverflow: true,
          tableHeight: `${model.table_height}px`,
          allowInsertRow: false,
          allowManualInsertRow: false,
          allowInsertColumn: true,
          allowManualInsertColumn: false,
          allowRenameColumn: true,
          allowDeleteColumn: true,
          allowDeleteRow: true,
          columnSorting: false,
          columnDrag: false,
          columnResize: true,
          rowDrag: false,
          rowResize: false,
          minSpareCols: 0,
          minSpareRows: 0,
        },
      ],
      onbeforeinsertcolumn: (instance, inserted) => {
        if (inserted.some((column) => isFixed(column.column))) {
          return false
        }
        for (const column of inserted) {
          Object.assign(column.options, { title: "", type: "text", align: "left", width: COLUMN_WIDTH })
        }
      },
      oninsertcolumn: (instance, inserted) => nameColumn(inserted[0].column, true),
      onbeforedeletecolumn: (instance, removed) => !removed.some(isFixed),
      onafterchanges: sendTable,
      ondeleterow: sendTable,
      ondeletecolumn: sendTable,
      onchangeheader: sendTable,
    })[0]
    // The session names identify the rows, so the row numbers are hidden.
    worksheet.hideIndex()
  }

  container.addEventListener("dblclick", (event) => {
    const heading = event.target.closest("thead td[data-x]")
    if (heading && !isFixed(heading.dataset.x)) {
      nameColumn(heading.dataset.x, false)
    }
  })
  // With whole rows or columns selected, Delete clears their cells, as in other spreadsheets,
  // instead of asking to delete them.
  // The grid reads keys on the document, so this listener sits there too, ahead of it.
  function clearInsteadOfDeleting(event) {
    if ((event.key === "Delete" || event.key === "Backspace") && jspreadsheet.current === worksheet && !worksheet.edition) {
      worksheet.selectedRow = null
      worksheet.selectedHeader = null
    }
  }
  document.addEventListener("keydown", clearInsteadOfDeleting, true)
  model.on("remove", () => document.removeEventListener("keydown", clearInsteadOfDeleting, true))

  model.on("msg:custom", (message) => {
    if (message.type === "add_column") {
      worksheet.insertColumn(1, worksheet.getHeaders(true).length - 1, false)
    }
  })

  build()
  model.on("table", () => {
    if (snapshot() !== sent) {
      build()
    }
  })
}
