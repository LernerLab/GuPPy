# Average results across sessions

Group analysis pools an event's response across several output runs into one averaged result,
covering the PSTH, peak/AUC, transient frequency and amplitude, and cross-correlation. The
averaged output has one column per member run where a single session's output has one column per
trial, which gives you a cohort- or animal-level view without reading each session's plot
separately. Group analysis is optional. Most analyses only need per-session results, and those
never touch the group steps.

You make groups by recording facts about your sessions in a table, such as each session's subject
or treatment, and choosing the column to group by. Each value in that column becomes one group, so a
`treatment` column holding `saline` and `drug` gives a `saline` group and a `drug` group.

## Before you start

Run Step 1 through Step 4 on every session you want to include; see
[Your First Analysis](../tutorials/first_analysis.md) for that workflow. A group averages each
session's PSTH output, so a run can join a group once Step 4 has finished for it.

Every session in a group needs the same recording-site labels, the names you gave the channels on
Step 1's Label Stores page, such as `DMS` or `DLS`. Group Analysis stops with an error naming the
group whose sites disagree. Event labels may differ between sessions: each event is averaged over the
sessions that recorded it.

## Record facts about each session

1. In the Input Folder Selection card, select the sessions you want to group.
2. Click **Label Groups** in the sidebar. The page shows a table with one row for each selected
   session, named by its path below the input root folder, beside its selected run names and the
   recording sites Step 1 labeled in them.
3. Add a column for each fact that separates the sessions you want to compare, such as `treatment`,
   by right-clicking a heading.
4. Fill in each session's value. Each change is saved as you make it.

The table is saved as `guppy_session_table.csv` in the output root folder, and it keeps its rows
and columns between visits. You can also edit it in a spreadsheet program while the Label Groups
page is closed.

## Make groups from columns

5. Click **Group by** in the heading of each column to compare by. It changes to show how many
   groups the selected sessions make, and any selected session with no value in that column is
   highlighted. Click it again to stop grouping by that column. The recording sites of every
   session in a group whose sessions record from different sites are highlighted too, so you can
   fix the labels or the grouping before running Group Analysis. A legend under the table counts
   the sessions each kind of highlight marks.

Each chosen column makes its own groups: choosing `subject` and `sex` makes one group per subject
and one per sex. Every selected session needs a value in each chosen column. A value names its group's folder, so it may not contain path
separators, `..`, `_output_` or `_group`.

## Make groups from run names

To compare runs of the same sessions, such as two parameter sets, click **Group by** in the
**run name** heading instead. The column lists each session's runs selected in the Output Folder
Selection card. Group Analysis makes one group for each run name, holding every selected session's
run of that name, and writes it to `groups/run name/<run name>_group/`.

## Run Group Analysis

6. In the Output Folder Selection card, select one run for each session. A group made from a column
   takes one run from each session, so a session with two runs selected stops the step with a
   message naming it.
7. Click **Group Analysis** in the sidebar. It makes the groups of every chosen column.

Each group is written to `groups/<column>/<value>_group/` under the output root folder, so groups
made from different columns never overwrite each other.

## View the groups

Click **Open Visualization** in the sidebar. The groups Group Analysis wrote for the chosen
**Compare By** columns are listed in the **Output Folder** dropdown at the start of each dashboard
tab's toolbar, after any selected session runs. A group's dashboard has one line per member session
where a session's dashboard has one line per trial. The **Across Runs** tab draws the mean PSTH of
one event from each group and run, overlaid or side by side, so groups can be compared on one plot.

To view only the groups, leave **Compare By** set and deselect the sessions before clicking
**Open Visualization**.

```{image} ../_static/images/group_psth_plot.png
:alt: The Visualization dashboard's PSTH plot for a group, showing the averaged trace with a shaded error band across member runs
:width: 100%
```

## What Group Analysis writes

Each group folder holds the same kinds of results as a run folder, with one column or row per member
session where a run folder has one per trial: the group PSTH, peak and AUC, transient frequency and
amplitude, and cross-correlation, plus tonic means and covariate correlations when every member has
them. `group_members.json` lists the run folders the group averaged. Binned metrics are not
combined, since each session's bins sit on its own clock. See
[Output data model](../reference/outputs.md#group-analysis-group-directories) for the file layout.

## Re-running

Group Analysis rebuilds each group from the current selection and the members' current outputs
every time. After re-analyzing a session, changing which sessions are selected, or changing a value
in the table, click **Group Analysis** again.
