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
// Tabler's "stack-2" icon: the toggle that chooses the column a table is grouped by.
const GROUP_ICON =
  '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" ' +
  'stroke-linecap="round" stroke-linejoin="round"><path d="M12 4l-8 4l8 4l8 -4l-8 -4"/>' +
  '<path d="M4 12l8 4l8 -4"/><path d="M4 16l8 4l8 -4"/></svg>'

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

  // Marks the chosen column: its heading's toggle and note, and the flagged rows' cells in it.
  // Everything added to a heading carries no text, since the grid reads a column's name from its heading's text.
  function decorate() {
    if (!worksheet || naming) {
      return
    }
    const headers = worksheet.getHeaders(true)
    const chosen = headers.indexOf(model.chosen_column)
    // The first column names the rows, so it is the one column the table cannot be grouped by.
    worksheet.headers.forEach((heading, index) => {
      if (index === 0) {
        return
      }
      let toggle = heading.querySelector(".guppy-group-toggle")
      if (!toggle) {
        toggle = document.createElement("span")
        toggle.className = "guppy-group-toggle"
        toggle.innerHTML = GROUP_ICON
        toggle.addEventListener("mousedown", (event) => event.stopPropagation())
        toggle.addEventListener("mouseenter", () => showTooltip(toggle))
        toggle.addEventListener("mouseleave", () => tooltip.remove())
        toggle.addEventListener("click", (event) => {
          event.stopPropagation()
          const name = worksheet.getHeader(heading.dataset.x)
          model.chosen_column = model.chosen_column === name ? "" : name
          tooltip.remove()
        })
        heading.appendChild(toggle)
      }
      const isChosen = index === chosen
      heading.classList.toggle("guppy-chosen", isChosen)
      heading.dataset.note = isChosen ? model.chosen_column_note : ""
      toggle.dataset.tooltip = isChosen
        ? "Grouped by this column. Click to stop grouping."
        : "Group by this column: Group Analysis makes one group for each value in it."
    })
    const flagged = new Set(model.flagged_rows)
    container.querySelectorAll("tbody td[data-x]").forEach((cell) => {
      const isFlagged = Number(cell.dataset.x) === chosen && flagged.has(Number(cell.dataset.y))
      cell.classList.toggle("guppy-flagged", isFlagged)
      cell.title = isFlagged ? "Group Analysis needs a value here" : ""
    })
  }

  // New columns go after the read-only ones, so only the last of those offers inserting one.
  function isLastFixedInsertAfter(column, item) {
    return item.title === "Insert a new column after" && Number(column) === model.read_only_columns - 1
  }

  const tooltip = document.createElement("div")
  tooltip.className = "guppy-tooltip"

  // Shown under the toggle at once, kept inside the grid when the toggle is at its right edge.
  function showTooltip(toggle) {
    tooltip.textContent = toggle.dataset.tooltip
    container.appendChild(tooltip)
    const bounds = container.getBoundingClientRect()
    const anchor = toggle.getBoundingClientRect()
    const left = Math.min(anchor.left - bounds.left - 12, bounds.width - tooltip.offsetWidth - 8)
    tooltip.style.left = `${Math.max(left, 0)}px`
    tooltip.style.top = `${anchor.bottom - bounds.top + 6}px`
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
      decorate()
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
      .filter((item) => !(isFixed(column) && /column/.test(item.title) && !isLastFixedInsertAfter(column, item)))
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
            width: index === 0 ? model.first_column_width : COLUMN_WIDTH,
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
      onafterchanges: () => {
        sendTable()
        decorate()
      },
      ondeleterow: sendTable,
      ondeletecolumn: sendTable,
      onchangeheader: () => {
        sendTable()
        decorate()
      },
    })[0]
    // The session names identify the rows, so the row numbers are hidden.
    worksheet.hideIndex()
    decorate()
  }

  container.addEventListener("dblclick", (event) => {
    const heading = event.target.closest("thead td[data-x]")
    if (heading && !isFixed(heading.dataset.x)) {
      nameColumn(heading.dataset.x, false)
    }
  })
  // Keys behave as in other spreadsheets. With whole rows or columns selected, Delete clears their cells
  // instead of asking to delete them, and Enter or F2 opens the selected cell for editing.
  // The grid reads keys on the document, so this listener sits there too, ahead of it.
  function handleKeys(event) {
    if (jspreadsheet.current !== worksheet || worksheet.edition) {
      return
    }
    if (event.key === "Delete" || event.key === "Backspace") {
      worksheet.selectedRow = null
      worksheet.selectedHeader = null
    } else if ((event.key === "Enter" || event.key === "F2") && worksheet.selectedCell) {
      const [column, row] = worksheet.selectedCell.map(Number)
      if (!worksheet.isReadOnly(column, row)) {
        event.preventDefault()
        event.stopImmediatePropagation()
        worksheet.openEditor(worksheet.records[row][column].element, false)
      }
    }
  }
  document.addEventListener("keydown", handleKeys, true)
  model.on("remove", () => document.removeEventListener("keydown", handleKeys, true))

  build()
  model.on("table", () => {
    if (snapshot() !== sent) {
      build()
    }
  })
  model.on(["chosen_column", "chosen_column_note", "flagged_rows"], decorate)
}
