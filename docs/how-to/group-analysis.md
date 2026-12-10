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
this experiment gets `groups/treatment/drug_group/` and `groups/treatment/saline_group/`.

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

## Count each animal once

Group Analysis treats each column of a group's PSTH as an independent sample. That holds when every
session comes from a different animal, but an animal's sessions resemble each other more than they
resemble another animal's. When one animal contributes several sessions to a group, averaging them as
separate samples overstates the group's *n*, narrows its error band, and makes the significance test
report effects more often than it should. This is pseudoreplication: the replicates are sessions,
while the question is about animals.

To count each animal once, choose `subject` in the **Average Within** box above the table on the
Label Groups page. Group Analysis then averages each subject's sessions into one response per
subject, and computes the group mean, standard error and significance test across subjects. A group
of five animals with ten sessions each has an *n* of five. The group's PSTH has one column per
subject, labeled by its value, and the tonic and covariate-correlation summaries count subjects.

Further columns nest inside the first. With `subject` then `day`, sessions recorded on the same day
are averaged first, then each subject's days, then the subjects. Each level counts equally in the
level above it, so a day with three sessions weighs the same as a day with one. Every selected
session needs a value in each Average Within column, and its empty cells are flagged in the table
like those of a column you group by. A column you group by cannot also be averaged within, since each
of its groups holds a single value of it.

In this guide's experiment each mouse has one saline and one drug session, so every group already
holds one session per mouse and averaging within `subject` changes nothing. It matters when a group
holds several sessions of the same mouse, such as a group made by genotype over many days.

Averaging has costs. The spread between a subject's sessions is discarded, and every subject counts
equally whether it contributed one session or ten. Lazic (2010) lists averaging as a remedy for
pseudoreplication and names both drawbacks. McNabb and Murayama (2021) found in simulation that a
test on subject averages controls false positives for two-level data, and that it stays close to a
mixed-effects model when the number of sessions per subject varies moderately. When it varies
substantially they suggest weighting each subject's average by its inverse variance, which GuPPy
does not do. Their results cover two levels only.

## Re-running

Group Analysis rebuilds each group from the current selection and the sessions' current results
every time it runs. After re-analyzing a session, changing which sessions are selected, or changing
a value in the table, click **Group Analysis** again.

Each group folder holds the same kinds of results as a run folder, plus `group_members.json`, which
lists the run folders the group averaged. See
[Output data model](../reference/outputs.md#group-analysis-group-directories) for the file layout.

## Further reading

Lazic SE (2010). The problem of pseudoreplication in neuroscientific studies: is it affecting your
analysis? *BMC Neuroscience* 11:5. [doi:10.1186/1471-2202-11-5](https://doi.org/10.1186/1471-2202-11-5)

McNabb CB, Murayama K (2021). Unnecessary reliance on multilevel modelling to analyse nested data
in neuroscience: When a traditional summary-statistics approach suffices. *Current Research in
Neurobiology* 2:100024. [doi:10.1016/j.crneur.2021.100024](https://doi.org/10.1016/j.crneur.2021.100024)
