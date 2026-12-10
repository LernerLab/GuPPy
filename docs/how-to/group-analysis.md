# Average results across sessions

Group analysis pools an event's response across several output runs into one averaged result,
covering the PSTH, peak/AUC, transient frequency and amplitude, and cross-correlation. The
averaged output has one column per member run where a single session's output has one column per
trial, which gives you a cohort- or animal-level view without reading each session's plot
separately. Group analysis is optional. Most analyses only need per-session results, and those
never touch the group steps.

A group is a named directory of its own, so several can sit side by side. You might keep a
`saline_group` and a `cocaine_group` and visualize both at once. Every control on the page that
defines a group is described in the [Label Groups](../reference/pages/label-groups.md) reference.

## Before you start

Run **Step 1** through **Step 4** on every session you want to include; see
[Your First Analysis](../tutorials/first_analysis.md) for that baseline workflow.

Every member run needs the same **recording-site labels**, meaning the names you gave the
channels on Step 1's Label Stores page, such as `DMS` or `DLS`. Behavioral **event** labels may
differ between members, and each event is averaged over the members that recorded it.

## Defining a group

1. Click **Label Groups** in the sidebar. A Label Groups tab opens beside the form.
2. Leave the mode at **create_new_group**.
3. In **Member Runs to Average**, pick the run folders to average.
4. Type a **Group Name** and pick the directory to hold the group in **Destination Directory for
   the New Group**.
5. Click **Save Group Definition**.

   ```{image} ../_static/images/label_groups_page.png
   :alt: The Label Groups page, with the member-runs browser on the left and the group name and destination browser on the right
   :width: 100%
   ```

This creates `<destination>/<name>_group/`, which records the group's members and holds no
results yet.

To change a group's members later, open **Label Groups** again, switch the mode to
**edit_existing_group**, and pick the `<name>_group` directory. Its members load into the member
browser, ready to adjust. Save again.

## Selecting and averaging

1. Open the [Group Output Folder Selection](../reference/parameters.md#group-output-folder-selection)
   card and tick the `<name>_group` directories you want to work with. The same selection serves
   both averaging and visualization.
2. Click **Group Analysis** in the sidebar.

Each selected group is averaged from its members into its own directory. See
[Output data model](../reference/outputs.md#group-analysis-group-directories) for the files it
writes.

## Visualizing a group

1. With the groups ticked under **Group Output Folder Selection**, click **Open Visualization** in
   the sidebar. No session runs need to be selected.
2. Pick the group in the **Output Folder** dropdown of a dashboard tab.

A group's dashboard has one line per member run where a session's dashboard has one line per
trial.

```{image} ../_static/images/group_psth_plot.png
:alt: The Visualization dashboard's PSTH plot for a group, showing the averaged trace with a shaded error band across member runs
:width: 100%
```

## Re-running

Group Analysis recomputes a group's results from its members' current outputs every time. After
re-analyzing a member, click **Group Analysis** again. To add or drop a member, edit the group in
**Label Groups** first, then re-run.
