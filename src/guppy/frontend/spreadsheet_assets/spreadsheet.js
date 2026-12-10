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
const MINIMUM_HEIGHT = 240

export function render({ model, el }) {
  const container = document.createElement("div")
  container.className = "guppy-spreadsheet"
  el.appendChild(container)
  const root = el.getRootNode()
  let worksheet = null
  let sent = null
  let naming = false
  // Once a column is resized by hand, the widths are the user's and are no longer fitted to the page.
  let resized = false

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

  // Marks the chosen columns: each heading's pill, which shows its note, and the flagged cells in each.
  // Everything added to a heading carries no text, since the grid reads a column's name from its heading's text.
  const FLAG_TITLES = {
    "missing": "Group Analysis needs a value here",
    "mixed sites": "This session's group mixes recording sites, which Group Analysis cannot average",
  }

  function decorate() {
    if (!worksheet || naming) {
      return
    }
    const headers = worksheet.getHeaders(true)
    // The first column names the rows, so the table cannot be grouped by it, nor by a plain column.
    worksheet.headers.forEach((heading, index) => {
      if (index === 0) {
        return
      }
      const isPlain = model.plain_columns.includes(headers[index])
      heading.classList.toggle("guppy-plain", isPlain)
      if (isPlain) {
        heading.querySelector(".guppy-group-toggle")?.remove()
        return
      }
      let toggle = heading.querySelector(".guppy-group-toggle")
      if (!toggle) {
        toggle = document.createElement("span")
        toggle.className = "guppy-group-toggle"
        toggle.addEventListener("mousedown", (event) => event.stopPropagation())
        toggle.addEventListener("mouseenter", () => showTooltip(toggle))
        toggle.addEventListener("mouseleave", () => tooltip.remove())
        toggle.addEventListener("click", (event) => {
          event.stopPropagation()
          const name = worksheet.getHeader(heading.dataset.x)
          model.chosen_columns = model.chosen_columns.includes(name)
            ? model.chosen_columns.filter((column) => column !== name)
            : [...model.chosen_columns, name]
          tooltip.remove()
        })
        heading.appendChild(toggle)
      }
      const isChosen = model.chosen_columns.includes(headers[index])
      heading.classList.toggle("guppy-chosen", isChosen)
      toggle.dataset.label = isChosen ? model.column_notes[headers[index]] || "" : "Group by"
      toggle.dataset.tooltip = isChosen
        ? "Grouped by this column. Click to stop grouping by it."
        : "Group by this column: Group Analysis makes one group for each value in it."
    })
    container.querySelectorAll("tbody td[data-x]").forEach((cell) => {
      const header = headers[Number(cell.dataset.x)]
      const flagged = model.flagged_cells[header] || []
      const kind = flagged.includes(Number(cell.dataset.y)) ? model.flag_kinds[header] : null
      cell.classList.toggle("guppy-flagged-missing", kind === "missing")
      cell.classList.toggle("guppy-flagged-mixed-sites", kind === "mixed sites")
      cell.title = kind ? FLAG_TITLES[kind] : ""
    })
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

  // Widens the columns after the first to fill the grid's width, and the grid to fill the window's height.
  // The widths are set on the columns, not stretched by CSS, so resizing one column leaves the others alone.
  function fit() {
    if (!worksheet || !container.isConnected) {
      return
    }
    // The grid scrolls its own rows, so it is shortened by however far it would make the page scroll too.
    const top = worksheet.content.getBoundingClientRect().top
    let height = Math.max(MINIMUM_HEIGHT, window.innerHeight - top)
    worksheet.content.style.maxHeight = `${height}px`
    const page = scrollingAncestor()
    if (page) {
      height = Math.max(MINIMUM_HEIGHT, height - (page.scrollHeight - page.clientHeight))
      worksheet.content.style.maxHeight = `${height}px`
    }
    const count = worksheet.headers.length
    if (resized || count < 2) {
      return
    }
    // A few pixels are left over, since the cell borders would otherwise show a sideways scrollbar.
    const spare = worksheet.content.clientWidth - 4 - model.first_column_width - COLUMN_WIDTH * (count - 1)
    const width = COLUMN_WIDTH + Math.max(0, Math.floor(spare / (count - 1)))
    for (let column = 1; column < count; column++) {
      worksheet.cols[column].colElement.setAttribute("width", width)
      worksheet.options.columns[column].width = width
    }
  }

  // The nearest element above the grid that scrolls, looking through the shadow roots Panel draws into.
  function scrollingAncestor() {
    let node = el.parentNode || el.getRootNode().host
    while (node && node !== document) {
      if (node.nodeType === Node.ELEMENT_NODE && /auto|scroll/.test(getComputedStyle(node).overflowY)) {
        return node
      }
      node = node.parentNode || node.host
    }
    return document.scrollingElement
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
          tableHeight: `${MINIMUM_HEIGHT}px`,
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
      oninsertcolumn: (instance, inserted) => {
        fit()
        nameColumn(inserted[0].column, true)
      },
      onresizecolumn: () => {
        resized = true
      },
      onbeforedeletecolumn: (instance, removed) => !removed.some(isFixed),
      onafterchanges: () => {
        sendTable()
        decorate()
      },
      ondeleterow: sendTable,
      ondeletecolumn: () => {
        fit()
        sendTable()
      },
      onchangeheader: () => {
        sendTable()
        decorate()
      },
    })[0]
    // The session names identify the rows, so the row numbers are hidden.
    worksheet.hideIndex()
    resized = false
    fit()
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

  // Fitted again when the grid is laid out, which happens after it is built when its tab opens, and when the window resizes.
  const observer = new ResizeObserver(() => fit())
  observer.observe(container)
  window.addEventListener("resize", fit)
  model.on("remove", () => {
    observer.disconnect()
    window.removeEventListener("resize", fit)
  })

  build()
  model.on("table", () => {
    if (snapshot() !== sent) {
      // Fitted again when the grid is laid out, which happens after it is built when its tab opens, and when the window resizes.
  const observer = new ResizeObserver(() => fit())
  observer.observe(container)
  window.addEventListener("resize", fit)
  model.on("remove", () => {
    observer.disconnect()
    window.removeEventListener("resize", fit)
  })

  build()
    }
  })
  model.on(["chosen_columns", "plain_columns", "column_notes", "flagged_cells", "flag_kinds"], decorate)
}
