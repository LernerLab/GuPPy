# Record what each session is

An experiment's comparisons depend on facts about each session: which subject it came from, the
subject's sex, the condition it was recorded under. The session table is where GuPPy keeps those
facts for a whole project. It has one row for each session folder you have selected for the project,
and you add a column for each fact you want to record.

This is an **optional** step, and it sits at the top of the sidebar because it describes the project
as a whole.

## Opening the table

1. Choose the input root folder and the output root folder in the **Root Folder Selection** card.
2. Select the session folders on the homepage as you would for any other step. To select many at
   once, see [Select many sessions at once](select-many-sessions.md).
3. Click **Session Table** in the sidebar. A Session Table tab opens beside the form.

Opening the table creates `guppy_session_table.csv` in the output root folder, or adds a row for
each selected session it does not list yet. Each session is named in the `session` column by its
path below the input root folder, such as `subject1/session1`. Sessions selected on an earlier
visit keep their rows, so you can select a few sessions at a time and the table grows to cover the
whole project.

## Adding and filling columns

1. Type a name in **New Column**, such as `subject`, and click **+ Add Column**.
2. Click a cell to type its value.
3. To give many sessions the same value, check their rows with the boxes at the left of the table,
   pick the column and type the value beside **Fill Checked Rows**, and click it.
4. Click **Save** to write the table to disk. Nothing you change on the page reaches the file until
   you save.

**Remove Column** deletes a column you added, along with its values. The `session` column cannot be
edited or removed.

To drop sessions from the table, check their rows and click **Delete Checked Rows**, then **Save**.
A deleted session gets an empty row again if it is selected on the homepage the next time you open
the table.

## Editing the table elsewhere

`guppy_session_table.csv` is an ordinary CSV, and the file is what GuPPy reads. You can fill it in
a spreadsheet program, or write it from a script, as long as it keeps a `session` column that lists
each session once. Every value is read back as the text you wrote. Reopen the Session Table page
after editing the file elsewhere, since saving from a page opened earlier writes over those edits.

GuPPy never removes a row on its own. A session whose folder has been moved or deleted keeps its row
and its values until you delete the row.
