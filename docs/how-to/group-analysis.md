# Average results across sessions

Group analysis pools an event's response across several output runs into one averaged result,
covering the PSTH, peak/AUC, transient frequency and amplitude, and cross-correlation. The
averaged output has one column per member run where a single session's output has one column per
trial, which gives you a cohort- or animal-level view without reading each session's plot
separately. Group analysis is optional. Most analyses only need per-session results, and those
never touch the group steps.

Groups come from the project's session table. Each value of a session-table column becomes a
group, so a `drug` column holding `saline` and `cocaine` gives a `saline_group` and a
`cocaine_group` that can be visualized side by side.

## Before you start

Group analysis averages results that already exist on disk. Run **Step 1** through **Step 4** on
every session you want to include first; see [Your First Analysis](../tutorials/first_analysis.md)
for that baseline workflow. A run folder can join a group once it has its own PSTH output.

Every member run also needs the same **recording-site labels**, meaning the names you gave the
channels on Step 1's Label Stores page, such as `DMS` or `DLS`. GuPPy checks this when the step
runs and stops with an error naming the mismatched run if the sites disagree.

Behavioral **event** labels are free to differ between members. Averaging a `novelobject` session
alongside a `novelfemale1` session works, and GuPPy averages each event over just the members that
recorded it.

## Describing the sessions

The session table is `guppy_session_table.csv` in the output root folder. It has one row per
session, named in its `session` column by the session folder's path below the input root folder,
and any other columns you add, such as `subject`, `sex` or `drug`. You can edit it in a spreadsheet
program. A column is what groups are made from, so record each fact that separates the sessions you
want to compare in a column of its own.

## Averaging

1. Select the sessions to group in the Input Folder Selection card, and one run for each of them
   in the Output Folder Selection card. A group takes one run from each session, so a session with
   two runs selected stops the step with a message naming it.
2. Open the **Groups** card and pick the session-table column to compare by in **Compare By**. The
   card lists the groups the selected sessions make and how many sessions each holds, and names any
   selected session that has no value in that column.
3. Click **Group Analysis** in the sidebar.

The selected sessions are split by their value in the chosen column, and the sessions sharing a
value are averaged into `groups/<column>/<value>_group/` under the output root folder. Every
selected session needs a value, and the value names the group folder, so it may not contain path
separators, `..`, `_output_` or `_group`. Re-running rebuilds each group from the current
selection, so deselecting a session or changing its value in the session table drops its columns
from the group.

## Visualizing a group

A group folder behaves like any other run folder in the visualizer. With a column chosen in
**Compare By**, **Open Visualization** opens a dashboard for each group Group Analysis has written
for that column, alongside a dashboard for each selected session run, so a group and an individual
session can be compared in one click. Step 5 also accepts an empty session selection while a
column is chosen, which opens the groups on their own.

One dashboard opens per group, with one line per member run where a session's dashboard has one
line per trial.

```{image} ../_static/images/group_psth_plot.png
:alt: The Visualization dashboard's PSTH plot for a group, showing the averaged trace with a shaded error band across member runs
:width: 100%
```

## Comparing groups

When the chosen column has two or more values, Group Analysis compares every pair of its groups
after averaging them, on each event, recording site and metric both hold. Each comparison is
written to `groups/<column>/<valueA>_vs_<valueB>_comparison/`, with values in alphabetical order
and differences taken as A minus B. With **Compute PSTH Significance?** on, each comparison also
gets a bootstrap confidence interval on the difference between the groups and the stretches where
it excludes zero.

Whether the comparison is paired is read off the groups. Groups holding the same units, such as
drug and saline sessions from the same animals averaged within each subject, are compared within
each unit; groups with no unit in common, such as males and females, are compared as independent
samples. See [PSTH significance](../explanation/psth_significance.md#comparing-two-groups) for what
each design tests.

**Open Visualization** opens a comparison page beside the group dashboards for every pair Group
Analysis compared. It draws both group means on one plot and the difference between them below it.

## What lands on disk

In each `groups/<column>/<value>_group/` directory:

| File | Contents |
|------|----------|
| `group_members.json` | The run folders this group averaged, in averaging order |
| `GuPPyParamtersUsed.json` | The parameters the averaging ran under |
| `completed_steps.json` | When Group Analysis last finished for this group |
| `storesList.csv` | The store mapping, listing the events the group actually holds |
| `<event>_<site>_<metric>.h5` | Group PSTH: one column per member run |
| `peak_AUC_<event>_<site>_<metric>.h5` / `.csv` | Every member's peak/AUC rows concatenated |
| `freqAndAmp_<metric>.h5` / `.csv` | One row per member run |
| `cross_correlation_output/corr_*.h5` | One column per member run |
| `group_tonic_<site>.h5` / `.csv` | Every member's tonic epoch means, one row per member and epoch |
| `group_tonic_summary_<site>.h5` / `.csv` | Each epoch's mean, standard error and member count across members |
| `group_covariate_correlations_<site>.h5` / `.csv` | Every member's covariate correlations, one row per member, metric and covariate |
| `group_covariate_correlations_summary_<site>.h5` / `.csv` | Each metric and covariate pair's mean, standard error and member count across members |

Group PSTH columns are named after the member run folder, and their order matches
`group_members.json`, so column *n* is member *n*.

The tonic and covariate-correlation tables are written only when the members hold those results.
Every member must hold them for the same recording sites, or Group Analysis stops with a message
naming the runs that lack them. Members must also be comparable: the same tonic epoch labels at
each recording site, and covariate correlations computed with the same **Bin Width (s)** over the same
covariates. Binned metrics are not combined across members, since each session's bins sit on its
own clock.

See [Output data model](../reference/outputs.md#group-analysis-group-directories) for the full
file layout, including the
[comparison directories](../reference/outputs.md#group-analysis-comparison-directories).

## Re-running

Group averaging recomputes a group's results from its members' current outputs every time, so
nothing accumulates across runs. After re-analyzing a member, or changing which sessions are
selected or what the session table records for them, click **Group Analysis** again.
