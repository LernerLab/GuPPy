# Analyze a group of sessions

This guide walks through comparing the reward response of mice on drug days with their response on
saline days. The experiment has four mice, each recorded on two days, and each mouse got saline on
one day and the drug on the other. The sessions are stored one folder per day inside a folder per
mouse:

```text
<input root folder>/
├── mouse1/
│   ├── day1/
│   └── day2/
├── mouse2/
│   ├── day1/
│   └── day2/
...
```

You will analyze each session on its own, record which treatment each session had, and let Group
Analysis average the drug sessions into one result and the saline sessions into another. The same
steps work for any fact that separates your sessions, such as sex, genotype, or cohort.

## Analyze each session

1. In the **Input Folder Selection** card, highlight the four mouse folders in **File Browser** and
   click **Smart Select** (`❯❯+`) to select all eight sessions. See
   [Select many sessions at once](select-many-sessions.md) for more ways to build a selection.
2. Run **Step 1: Label Stores** on every session. Give the same recording site to every session you
   plan to average together, here `control_dms` and `signal_dms`, because Group Analysis only
   averages sessions recorded from the same sites. Event labels may differ between sessions: each
   event is averaged over the sessions that recorded it.
3. In the **Output Folder Selection** card, select the run each session should contribute, and
   click **Run Steps 2–4**. A group averages the PSTH results Step 4 writes, so every session needs
   them before it can join a group.

## Record each session's treatment

4. Click **Label Groups** in the sidebar. A **Label Groups** tab opens beside **Home** with a table
   holding one row for each selected session, along with its selected run name and the recording
   sites Step 1 labeled in it.

   ```{image} ../_static/images/group_analysis_button.png
   :alt: The sidebar's Label Groups and Group Analysis steps, each with its button and a Not run yet status line
   :width: 50%
   ```

5. Right-click a heading, choose **Insert a new column after**, and name the column `treatment`.
   Add a `subject` column the same way, since the subject is worth keeping beside each session even
   when you do not group by it.
6. Type each session's values. Every change is saved as you make it, to `guppy_session_table.csv`
   in the output root folder, so the table is still there the next time you open the page. You can
   also edit that file in a spreadsheet program while the page is closed.
7. Click **Group by** in the `treatment` heading. It changes to show how many groups the selected
   sessions make, two in this experiment: `drug` and `saline`.

```{image} ../_static/images/group_session_table.png
:alt: The Label Groups page. A table lists the eight sessions, mouse1/day1 through mouse4/day2, with columns for run name, recording sites, subject, and treatment. The treatment heading reads 2 groups.
:width: 100%
```

Every selected session needs a value in each column you group by. Until it has one, its cell is
highlighted in red and a legend under the table counts the sessions still missing a value:

```{image} ../_static/images/group_missing_value.png
:alt: The last rows of the table, with mouse4/day2's empty treatment cell highlighted in red, and a legend below reading 1 session needs a value for Group Analysis
:width: 100%
```

The recording sites of a group whose sessions were recorded from different sites are highlighted in
amber, since such a group cannot be averaged. Relabel the stores in Step 1 or change the grouping
before going on.

A value becomes the name of its group's folder, so it may not contain path separators, `..`,
`_output_`, or `_group`.

## Run Group Analysis

8. Click **Group Analysis** in the sidebar.

Group Analysis writes each group to `groups/<column>/<value>_group/` in the output root folder, so
this experiment gets `groups/treatment/drug_group/` and `groups/treatment/saline_group/`. Once a
column is chosen, **Run Steps 2–4** runs Group Analysis too, after the session steps.

## Compare the groups

9. In the **Output Folder Selection** card, deselect the session runs, so that only the groups are
   shown, and click **Open Visualization**.
10. Choose the **Across Runs** tab. It draws the mean PSTH of one event from each group, with its
    standard error across the group's sessions.

```{image} ../_static/images/group_across_runs.png
:alt: The Across Runs tab overlaying the mean reward PSTH of the drug group and the saline group. The drug group's peak z-score is about 2.4 and the saline group's about 1.4.
:width: 100%
```

The other tabs show one group at a time, chosen with the **Output Folder** dropdown at the start of
each tab's toolbar. A group's results have one column per member session where a session's results
have one column per trial, so its heat map has one row per session.

## Other ways to group

Each column you choose makes its own groups. Choosing both `subject` and `treatment` makes one group
per mouse and one per treatment, written to `groups/subject/` and `groups/treatment/`.

To compare two analyses of the same sessions, such as two parameter sets, click **Group by** in the
**run name** heading. Group Analysis then makes one group for each run name selected in the
**Output Folder Selection** card, written to `groups/run name/<run name>_group/`. Grouping by any
other column takes one run from each session, so select only one run per session for it.

## Re-running

Group Analysis rebuilds each group from the current selection and the sessions' current results
every time it runs. After re-analyzing a session, changing which sessions are selected, or changing
a value in the table, click **Group Analysis** again.

Each group folder holds the same kinds of results as a run folder, plus `group_members.json`, which
lists the run folders the group averaged. See
[Output data model](../reference/outputs.md#group-analysis-group-directories) for the file layout.
