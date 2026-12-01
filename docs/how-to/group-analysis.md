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

GuPPy averages each **recording site** separately, matching sites by the names you gave the
channels on Step 1's Label Stores page, such as `DMS` or `DLS`. Give the same site the same name in
every session. A member with a site the others lack, such as one animal implanted in both `DMS` and
`NAc`, contributes it on its own: that site is averaged over the members that recorded it, and the
log notes how many that was.

Behavioral **event** labels are free to differ between members. Averaging a `novelobject` session
alongside a `novelfemale1` session works, and GuPPy averages each event over just the members that
recorded it.

## Sessions holding several animals

Some rigs record two animals in one session, so one session folder holds both animals' fibers as
separate recording sites, for example `DMS_A` and `DMS_B`. Each animal should join a group as a
member of its own, and its site should be averaged with the `DMS` of the other sessions. A session
folder with several recording sites is otherwise taken to be one animal with several sites.

Say which sites belong to which animal in the [session table](session-table.md):

1. Open the Session Table, check the session's row, and click **Split Checked Rows**. The session
   now has one row per animal, and the table gains a `recording_sites` column.
2. In each row's `recording_sites` cell, name that animal's sites, each followed by `=` and the
   name the site takes in groups: `DMS_A=DMS` for one animal and `DMS_B=DMS` for the other. An
   animal with several sites lists them separated by `;`, as in `DMS_A=DMS; NAc_A=NAc`. A site
   written without `=` keeps its own name.
3. Fill in the rest of each row, such as its `subject`, and click **Save**.

When you then pick that session's run on the Label Groups page, it joins the group once per row.
Each animal's columns in the group results are labeled with the run and the sites it covers, such as
`pair/output_1 (DMS_A)`. A recording site can belong to only one row, and once a session has
several rows, every one of them must name its sites.

## Defining a group

Groups follow the same pattern as individual runs. **Label Groups** defines one, and the **Group
Output Folder Selection** card picks which defined groups you are working with, once, for every
step that touches them.

1. Click **Label Groups** in the sidebar. A Label Groups tab opens beside the form.
2. Leave the mode at **create_new_group**.
3. Under **1 · What Goes into the Group?**, pick the member runs in **Member Runs to Average**. These are the
   run directories under the output root folder. They may live under different
   parent directories. A run of a session split into one row per animal joins once per animal.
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
| `group_members.json` | The members this group averaged, in averaging order |
| `GuPPyParamtersUsed.json` | The parameters the averaging ran under |
| `completed_steps.json` | When Label Groups and Group Analysis last finished for this group |
| `storesList.csv` | The store mapping, listing the events the group actually holds |
| `<event>_<site>_<metric>.h5` | Group PSTH: one column per member |
| `peak_AUC_<event>_<site>_<metric>.h5` / `.csv` | Every member's peak/AUC rows concatenated |
| `freqAndAmp_<metric>.h5` / `.csv` | One row per member |
| `cross_correlation_output/corr_*.h5` | One column per member, for pairs of sites of one animal |
| `group_tonic_<site>.h5` / `.csv` | Every member's tonic epoch means, one row per member and epoch |
| `group_tonic_summary_<site>.h5` / `.csv` | Each epoch's mean, standard error and member count across members |
| `group_covariate_correlations_<site>.h5` / `.csv` | Every member's covariate correlations, one row per member, metric and covariate |
| `group_covariate_correlations_summary_<site>.h5` / `.csv` | Each metric and covariate pair's mean, standard error and member count across members |

Group PSTH columns are named after the member run folder, followed by the sites it covers for
an animal of a shared session, and their order matches `group_members.json`, so column *n* is
member *n*.

The tonic and covariate-correlation tables are written only when the members hold those results.
Every member that records a site must hold them for that site, or Group Analysis stops with a
message naming the runs that lack them. Members must also be comparable: the same tonic epoch labels at
each recording site, and covariate correlations computed with the same **Bin Width (s)** over the same
covariates. Binned metrics are not combined across members, since each session's bins sit on its
own clock.

See [Output data model](../reference/outputs.md#group-analysis-group-directories) for the full
file layout.

## Re-running

Group averaging recomputes a group's results from its members' current outputs every time, so
nothing accumulates across runs. After re-analyzing a member, click **Group Analysis** again. To
add or drop a member, edit the group in **Label Groups** first, then re-run.
