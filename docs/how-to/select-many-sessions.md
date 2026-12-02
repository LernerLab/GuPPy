# Select many sessions at once

An experiment can hold dozens or hundreds of session folders, and lab folders
rarely put them all in one place: some subjects keep their sessions in a folder
of their own, others sit at the top level, and sometimes two subjects share a
folder. The **Input Folder Selection** card handles this around its
**Session Folders** browser: **Find Sessions**, beside **Selected files**,
selects every session under a folder in one click, and **Save Selection** and
**Load Selection**, below and above the browser, keep a selection so you only
build it once.

## Find every session under a folder

1. Set the **Input Root Folder** in the **Root Folder Selection** card.
2. In the **Session Folders** browser, move the folders that hold your sessions
   into **Selected files**. They can be any mix of subject folders, date
   folders, and single sessions. To search the whole input root folder, leave
   **Selected files** empty.
3. Click **Find Sessions**.

Each folder in **Selected files** is replaced by the session folders inside it,
however deep they sit. A folder with no session folders inside it stays, so
sessions you picked by hand are kept. A notification reports how many sessions
were found.

A session folder is a folder that holds a `.tsq`, `.doric`, `.ppd`, `.nwb`, or
`.csv` file and has no session folder inside it, so a subject folder holding a
spreadsheet beside its sessions is not mistaken for one. GuPPy does not look
inside run folders, group folders, or hidden folders. A folder that holds only
an unrelated CSV is still found; select it in **Selected files** and move it
back with **`<<`**, then save the selection so you do this once.

### Add only some of the sessions

Type into **Only Sessions Containing** before clicking **Find Sessions** to add
only the sessions whose path below the input root folder contains that text.
Case is ignored.

- `mouse3` adds every session with `mouse3` in its path, including those in a
  folder shared with another subject.
- `*` stands for any characters, and the text must then match the whole path,
  with `/` between folders: `subject1/*` adds the sessions directly inside
  `subject1`, and `*day1` adds every session whose folder name ends in `day1`.

The filter applies only to the sessions found, never to folders kept as they
are. To combine several searches, move the next folder into **Selected files**
after the first search, change the filter, and click **Find Sessions** again.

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
