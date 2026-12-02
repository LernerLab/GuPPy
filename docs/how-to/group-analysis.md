# Average results across sessions

Group analysis pools an event's response across several output runs into one averaged result,
covering the PSTH, peak/AUC, transient frequency and amplitude, and cross-correlation. The
averaged output has one column per member run where a single session's output has one column per
trial, which gives you a cohort- or animal-level view without reading each session's plot
separately. Group analysis is optional. Most analyses only need per-session results, and those
never touch the group steps.

A group is a named directory of its own, so several can sit side by side. You might keep a
`saline_group` and a `cocaine_group` and visualize both at once.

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

## Defining a group

Groups follow the same pattern as individual runs. **Label Groups** defines one, and the **Group
Output Folder Selection** card picks which defined groups you are working with, once, for every
step that touches them.

1. Click **Label Groups** in the sidebar. A Label Groups tab opens beside the form.
2. Leave the mode at **create_new_group**.
3. Under **1 · What Goes into the Group?**, pick the member runs in **Member Runs to Average**. These are the
   run directories under the output root folder. They may live under different
   parent directories.
4. Under **2 · Where Does the Group Go?**, type a **Group Name** and pick the destination
   directory in **Destination Directory for the New Group**. The name may not contain path separators, `..`, `_output_`, or `_group`.
5. Click **Save Group Definition**.

   ```{image} ../_static/images/label_groups_page.png
   :alt: The Label Groups page, with the member-runs browser on the left and the group name and destination browser on the right
   :width: 100%
   ```

This writes `<destination>/<name>_group/` containing `group_members.json`, which records the
group's membership, and `completed_steps.json`, which records that the group was defined. The group has no results at this point, much like a run folder
that holds `storesList.csv` before Step 2 fills it.

To change a group later, open Label Groups again and switch the mode to **edit_existing_group**.
Section 2 becomes **2 · Which Group Are You Editing?**, a browser for the group itself. Navigate to the `<name>_group` directory you
want to change and its recorded members load into the member browser, ready to adjust. Editing
works whether or not anything is selected on the homepage.

## Selecting and averaging

1. Open the **Group Output Folder Selection** card and tick the `<name>_group` directories you
   want to work with. This card is the group counterpart of Output Folder Selection, and you
   choose once: the same selection serves both averaging and visualization.
2. Click **Group Analysis** in the sidebar.

Each selected group is averaged from its recorded members into its own directory. Re-running
rebuilds a group's results from scratch, so dropping a member also drops its columns. The group's
definition survives the rebuild.

## Averaging within subjects

Each column a group averages counts as one independent sample. That holds when every member run comes from a different animal, but when one animal contributes several sessions, those sessions resemble each other more than they resemble another animal's. Averaging them as separate samples overstates the group's *n*, narrows its error band, and makes the significance test report effects more often than it should. This is pseudoreplication: the replicates are sessions, while the question is about animals.

A group can instead average its members within one or more columns before the group-level statistics. With `subject` as the column, GuPPy first averages each subject's sessions into one response per subject, then computes the group mean, the standard error and the significance test across subjects. A group of five animals with ten sessions each then has an *n* of five. The group PSTH and cross-correlation files hold one column per subject, labeled by the subject's value, and the tonic and covariate-correlation summaries count subjects in their `_n` column.

Further columns nest inside the first. With `subject` then `day`, sessions recorded on the same day are averaged first, then each subject's days, then the subjects. Each level counts equally in the level above it, so a day with three sessions weighs the same as a day with one.

The columns are ordinary columns of the [session table](session-table.md), with nothing like `subject` built in. The group records them, with every member's values, in its `group_members.json` (see [Output data model](../reference/outputs.md#group-analysis-group-directories)). Every member needs a value for each column, and Group Analysis stops with an error naming any member that lacks one.

Because the subjects' averages are independent of one another, the statistics across them answer a question about animals. The averaging has costs, though. The spread between a subject's sessions is discarded, and every subject counts equally whether it contributed one session or ten, so a subject's average is not weighted by how precisely it was measured. Lazic (2010) lists averaging as a remedy for pseudoreplication and names both drawbacks. McNabb and Murayama (2021) found in simulation that a test on subject averages controls false positives for two-level data, and that it stays close to a mixed-effects model when the number of sessions per subject varies moderately. When it varies substantially they suggest weighting each subject's average by its inverse variance, which GuPPy does not do. Their results cover two levels only, so with further nested columns the test across subjects is still made on independent averages, but no study cited here measures how well it performs.

## Visualizing a group

A group folder behaves like any other run folder in the visualizer, so there is no mode
to switch on and nothing to select a second time. Click **Open Visualization** in the sidebar.
Each selected run and group gets its own tab on the page that opens.

You can visualize a group on its own. Step 5 accepts an empty individual selection as long as a
group is ticked, so you can leave Output Folder Selection alone and open only the groups.

One dashboard opens per selected group, with one line per member run where a session's dashboard
has one line per trial. Any selected session runs open their own dashboards at the same time, so a
group and an individual session can be compared in one click.

```{image} ../_static/images/group_psth_plot.png
:alt: The Visualization dashboard's PSTH plot for a group, showing the averaged trace with a shaded error band across member runs
:width: 100%
```

## What lands on disk

In the `<name>_group/` directory:

| File | Contents |
|------|----------|
| `group_members.json` | The run folders this group averaged, in averaging order |
| `GuPPyParamtersUsed.json` | The parameters the averaging ran under |
| `completed_steps.json` | When Label Groups and Group Analysis last finished for this group |
| `storesList.csv` | The store mapping, listing the events the group actually holds |
| `<event>_<site>_<metric>.h5` | Group PSTH: one column per member run, or per subject when averaging within subjects |
| `peak_AUC_<event>_<site>_<metric>.h5` / `.csv` | Every member's peak/AUC rows concatenated |
| `freqAndAmp_<metric>.h5` / `.csv` | One row per member run |
| `cross_correlation_output/corr_*.h5` | One column per member run, or per subject |
| `group_tonic_<site>.h5` / `.csv` | Every member's tonic epoch means, one row per member and epoch |
| `group_tonic_summary_<site>.h5` / `.csv` | Each epoch's mean, standard error and member count across members |
| `group_covariate_correlations_<site>.h5` / `.csv` | Every member's covariate correlations, one row per member, metric and covariate |
| `group_covariate_correlations_summary_<site>.h5` / `.csv` | Each metric and covariate pair's mean, standard error and member count across members |

Group PSTH columns are named after the member run folder, and their order matches
`group_members.json`, so column *n* is member *n*. When the group averages within subjects, the
columns are named after the subjects instead, in the order they first appear among the members.

The tonic and covariate-correlation tables are written only when the members hold those results.
Every member must hold them for the same recording sites, or Group Analysis stops with a message
naming the runs that lack them. Members must also be comparable: the same tonic epoch labels at
each recording site, and covariate correlations computed with the same **Bin Width (s)** over the same
covariates. Binned metrics are not combined across members, since each session's bins sit on its
own clock.

See [Output data model](../reference/outputs.md#group-analysis-group-directories) for the full
file layout.

## Further reading

Lazic SE (2010). The problem of pseudoreplication in neuroscientific studies: is it affecting your
analysis? *BMC Neuroscience* 11:5. [doi:10.1186/1471-2202-11-5](https://doi.org/10.1186/1471-2202-11-5)

McNabb CB, Murayama K (2021). Unnecessary reliance on multilevel modelling to analyse nested data
in neuroscience: When a traditional summary-statistics approach suffices. *Current Research in
Neurobiology* 2:100024. [doi:10.1016/j.crneur.2021.100024](https://doi.org/10.1016/j.crneur.2021.100024)

## Re-running

Group averaging recomputes a group's results from its members' current outputs every time, so
nothing accumulates across runs. After re-analyzing a member, click **Group Analysis** again. To
add or drop a member, edit the group in **Label Groups** first, then re-run.
