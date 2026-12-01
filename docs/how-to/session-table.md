# Record what each session is

An experiment's comparisons depend on facts about each session: which subject it came from, the
subject's sex, the condition it was recorded under. The session table is where GuPPy keeps those
facts for a whole project. It has one row for each session folder under the input root folder, and
you add a column for each fact you want to record.

This is an **optional** step, and it sits at the top of the sidebar because it describes the project
as a whole. It reads only the two root folders, so no session needs to be selected on the homepage.

## Opening the table

1. Choose the input root folder and the output root folder in the **Root Folder Selection** card.
2. Click **Session Table** in the sidebar. A Session Table tab opens beside the form.

Opening the table creates `guppy_session_table.csv` in the output root folder, or adds a row for
each session found since it was last opened. Each session is named in the `session` column by its
path below the input root folder, such as `subject1/session1`.

GuPPy finds sessions by looking for the acquisition files it reads, so subjects nested in folders of
their own, sessions sitting directly in the input root folder, and a folder holding the sessions of
several subjects are all found in one pass. A folder counts as a session when it holds acquisition
files and no folder inside it does. Hidden folders, run folders, group folders and an output root
folder kept inside the input root folder are not searched.

## Adding and filling columns

1. Type a name in **New Column**, such as `subject`, and click **+ Add Column**.
2. Click a cell to type its value.
3. To give many sessions the same value, check their rows with the boxes at the left of the table,
   pick the column and type the value beside **Fill Checked Rows**, and click it.
4. Click **Save** to write the table to disk. Nothing you change on the page reaches the file until
   you save.

**Remove Column** deletes a column you added, along with its values. The `session` column cannot be
edited or removed.

If you add session folders while the page is open, click **Find New Sessions** to add their rows
without losing unsaved edits.

## Editing the table elsewhere

`guppy_session_table.csv` is an ordinary CSV, and the file is what GuPPy reads. You can fill it in
a spreadsheet program, or write it from a script, as long as it keeps a `session` column that lists
each session once. Every value is read back as the text you wrote. Reopen the Session Table page
after editing the file elsewhere, since saving from a page opened earlier writes over those edits.

GuPPy never removes a row. A session whose folder has been moved or deleted keeps its row and its
values; delete the row in the CSV yourself if you no longer want it.
