# Select many sessions at once

An experiment can hold dozens or hundreds of session folders, and lab folders
rarely put them all in one place: some subjects keep their sessions in a folder
of their own, others sit at the top level, and sometimes two subjects share a
folder. **Find Sessions**, below the **Session Folders** browser in the
**Input Folder Selection** card, selects them in one step instead of one
folder at a time.

## Find every session under a folder

1. Set the **Input Root Folder** in the **Root Folder Selection** card.
2. In the **Session Folders** browser, move the folders that hold your sessions
   into the **Selected files** pane. They can be any mix of subject folders,
   date folders, and single sessions. To take every session under the input
   root folder, leave the pane empty.
3. Click **Find Sessions**.

Each selected folder is replaced by every session folder below it, however deep
it sits. A selected folder with no session folders below it stays in the
selection, so single sessions you picked by hand are kept. A notification
reports how many sessions were found.

A session folder is any folder that directly holds a `.tsq`, `.doric`, `.ppd`,
`.nwb`, or `.csv` file. GuPPy does not search inside run folders, group folders,
or hidden folders. A folder that holds some other CSV, such as a spreadsheet of
notes, is found too; select it in the **Selected files** pane and move it back
with **`<<`**.

## Keep only some of the sessions

Type into **Session Filter** before clicking **Find Sessions** to keep only the
sessions whose path below the input root folder matches. Case is ignored.

- Plain text matches anywhere in the path: `mouse3` keeps every session with
  `mouse3` in a folder name, including those in a folder shared with another
  subject.
- `*` and `?` work as wildcards over the whole path, with `/` between folders:
  `subject1/*` keeps the sessions directly inside `subject1`, and `*day1` keeps
  every session whose folder name ends in `day1`, at any depth.

The filter applies only to the sessions found, never to folders kept as they
are. That lets you build a selection from several searches: after the first,
move the next folder into the selection, change the filter, and click
**Find Sessions** again. The sessions already selected stay.
