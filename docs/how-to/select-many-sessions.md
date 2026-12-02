# Select many sessions at once

An experiment can hold dozens or hundreds of session folders, and lab folders
rarely put them all in one place: some subjects keep their sessions in a folder
of their own, others sit at the top level, and sometimes two subjects share a
folder. The **Session Folders** browser in the **Input Folder Selection** card
has two buttons for this beside its usual arrows: **Smart Select** (`❯❯+`)
adds every session inside the folders you highlight, and `❮❮❮` empties
**Selected files**. **Save Selection** and **Load Selection** keep a selection
so you only build it once.

## Add every session inside a folder

1. Set the **Input Root Folder** in the **Root Folder Selection** card.
2. In **File Browser**, highlight the folders that hold your sessions. They can
   be any mix of subject folders, date folders, and single sessions. To take
   every session in the project, open the input root folder and highlight
   everything listed: click the first item, then shift-click the last.
3. Click **Smart Select** (`❯❯+`).

Every session folder inside the highlighted folders, however deep it sits, is
added to **Selected files**, beside whatever is already there. A highlighted
folder with no session folders inside it is added as it is, the way `❯❯` would
add it, so sessions you highlight directly are kept. A notification reports how
many sessions were added. To start over, click `❮❮❮` to empty
**Selected files**.

A session folder is a folder that holds a `.tsq`, `.doric`, `.ppd`, `.nwb`, or
`.csv` file and has no session folder inside it, so a subject folder holding a
spreadsheet beside its sessions is not mistaken for one. GuPPy does not look
inside run folders, group folders, or hidden folders. A folder that holds only
an unrelated CSV is still added; highlight it in **Selected files** and move it
back with `❮❮`, then save the selection so you do this once.

### Add only some of the sessions

Type into **Smart Select Filter**, above **File Browser**, before clicking
`❯❯+` to add only the sessions whose path below the input root folder contains
that text. Case is ignored.

- `mouse3` adds every session with `mouse3` in its path, including those in a
  folder shared with another subject.
- `*` stands for any characters, and the text must then match the whole path,
  with `/` between folders: `subject1/*` adds the sessions directly inside
  `subject1`, and `*/day1` adds every session folder named `day1`.

The filter applies only to the sessions Smart Select finds, never to a
highlighted folder added as it is, and it has no effect on `❯❯`.

## Save a selection and load it later

Below the browser, type a name into **Save Selection As** and click
**Save Selection** to save the session folders in **Selected files**. After
restarting GuPPy, pick the name from **Saved Selection** above the browser and
click **Load Selection**; it replaces whatever is in **Selected files**. A project
can keep several, for example `prototype` for the one subject you tune
parameters on and `all sessions` for the full run.

Each selection is a text file in `guppy_input_folder_selections/` inside the
output root folder, named after the selection, with one session per line
written as its path below the input root folder:

```text
subject1/day1
subject1/day2
subject2_day1
```

You can write or edit these files yourself, for example to build a selection
from a spreadsheet. Loading a selection that names a session folder no longer
in the input root folder stops with a message naming it.
