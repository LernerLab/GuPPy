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

## Record each session's subject and treatment

4. Click **Label Groups** in the sidebar. A **Label Groups** tab opens beside **Home** with a table
   holding one row for each selected session, along with its selected run name and the recording
   sites Step 1 labeled in it.

   ```{image} ../_static/images/group_analysis_button.png
   :alt: The sidebar's Label Groups and Group Analysis steps, each with its button and a Not run yet status line
   :width: 50%
   ```

5. Right-click a heading, choose **Insert a new column after**, and name the column `subject`.
   Add a `treatment` column the same way.
6. Type each session's values. Every change is saved as you make it, to `guppy_session_table.csv`
   in the output root folder, so the table is still there the next time you open the page. You can
   also edit that file in a spreadsheet program while the page is closed.

```{image} ../_static/images/group_session_table.png
:alt: The Label Groups page. The table lists the eight sessions, mouse1/day1 through mouse4/day2, with columns for run name, recording sites, subject, and treatment.
:width: 100%
```

## Choose the groups and the unit of analysis

7. On the **Home** tab, open the **Significance Testing** section of the **Parameter Selection**
   card and choose `treatment` in **Group By**. Group Analysis makes one group for each value in the
   column, two in this experiment: `drug` and `saline`.
8. Choose `subject` in **Unit of Analysis**. Each group then averages each mouse's sessions into one
   response and counts each mouse once. Both groups hold the same four mice, so drug and saline are
   compared within each mouse.
9. Set **Compute PSTH Significance?** to `True`, so that the comparison between the groups gets a
   confidence interval.

```{image} ../_static/images/group_significance_testing.png
:alt: The Significance Testing section of the Home tab, with treatment chosen in Group By, subject in Unit of Analysis, and Compute PSTH Significance set to True.
:width: 100%
```

Every selected session needs a value in each column you group by and in the unit of analysis column.
Until it has one, its cell on the **Label Groups** tab is highlighted in red and a legend under the
table counts the sessions still missing a value:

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

10. Click **Group Analysis** in the sidebar.

Group Analysis writes each group to `groups/<column>/<value>_group/` in the output root folder, and
the comparison of each pair of groups beside them. This experiment gets
`groups/treatment/drug_group/`, `groups/treatment/saline_group/`, and
`groups/treatment/drug_vs_saline_comparison/`.

## Compare the groups

11. Click **Open Visualization**. Along with the selected session runs, it offers the groups of
    each column chosen in **Group By**.
12. Choose the **PSTH Comparisons** tab. In the **Group A vs Group B** card, choose `treatment` in
    **Group By**, `drug` and `saline` as the two groups, and an event. Above the plots, the card
    names the comparison, how many units entered it, and whether it was paired. Below it, the card
    draws both groups' mean PSTHs with their standard errors, one trace per mouse, and the drug minus
    saline difference with its confidence interval and a bar over the stretches where the interval
    excludes zero.

```{image} ../_static/images/group_comparison.png
:alt: The Group A vs Group B card on the PSTH Comparisons tab, comparing drug with saline grouped by treatment for the reward event, with subject as the unit of analysis. Above the plots, the comparison reads drug minus saline, n reads 4 in both, and the design reads Paired. Three plots follow: the two groups' mean PSTHs with their standard errors, drug peaking near 2.4 and saline near 1.4; one trace per subject; and their difference with its 95% confidence interval. A red bar over each plot spans the stretches where the interval excludes zero, the longest running from just before the reward to about 5 seconds after it.
:width: 100%
```

The other tabs show one output folder at a time, chosen with the **Output Folder** dropdown at the
start of each tab's toolbar. A group's results have one column per mouse where a session's results
have one column per trial, so its heat map has one row per mouse.

## Other ways to group

Each column you choose in **Group By** makes its own groups. Choosing both `sex` and `treatment`
makes one group per sex and one per treatment, written to `groups/sex/` and `groups/treatment/`.
Groups are compared only with the other groups of the same column.

**Unit of Analysis** offers every session-table column you do not group by, such as `litter` or
`cage`, and each unit's sessions are averaged together directly. Leave it at `Session` when each
animal contributes one session.

To compare two analyses of the same sessions, such as two parameter sets, choose `run name` in
**Group By**. Group Analysis then makes one group for each run name selected in the **Output Folder
Selection** card, written to `groups/run name/<run name>_group/`. Grouping by any other column takes
one run from each session, so select only one run per session for it.

## Re-running

Group Analysis rebuilds each group from the current selection and the sessions' current results
every time it runs. After re-analyzing a session, changing which sessions are selected, changing a
value in the table, or changing **Group By** or **Unit of Analysis**, click **Group Analysis** again.

Each group folder holds the same kinds of results as a run folder, plus `group_members.json`, which
lists the run folders the group averaged. See
[Output data model](../reference/outputs.md#group-analysis-group-directories) for the file layout,
[Pseudoreplication](../explanation/pseudoreplication.md) for why each mouse should count once, and
[PSTH significance](../explanation/psth_significance.md#comparing-two-groups) for when a comparison is paired.
