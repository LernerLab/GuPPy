# Select Artifact Windows

Use this page to mark the parts of a recording to remove before the PSTH is computed. It saves the periods you mark and the removal method, and the **Remove Artifacts** button in the sidebar applies them. [Remove artifacts from a recording](../../how-to/artifact-removal.md) walks through the whole task.

To open the page, click **Select Artifact Windows** in the sidebar, between **Step 3: Preprocess** and **Step 4: PSTH Computation**. It opens in a tab beside the homepage. Each selected run needs Step 3's outputs first.

```{image} ../../_static/images/select_artifact_windows.png
:alt: The Select Artifact Windows page: Run Folder, Recording Site and Trace selectors and a Mark Artifacts / Navigate toggle above the signal trace, with a knocked-patchcord dropout shaded red; below it a row of start and end bounds for that period, the Add Period and Apply to All Recording Sites buttons, the Removal Method selector, and Save
```

## Toolbar

| Control | Description | Options |
|---------|-------------|---------|
| Run Folder | The run whose traces are shown and whose periods are saved. | the runs selected under **Output Folder Selection** |
| Recording Site | The recording site whose periods you are marking. | the run's recording sites |
| Trace | Which of the site's traces the plot shows. | `Control`, `Signal`, `Control Fit` (the signal with the fitted control drawn over it), each followed by the site, as in `Signal (dms)` |
| Drag Gesture | What dragging across the plot does. | `Mark Artifacts` (default), `Navigate` |

**Run Folder** names each run by its path below the deepest folder the selected runs share, so two subjects' `session1` runs stay apart.

**Trace** changes only the view. Periods belong to the recording site, so a period marked on one trace shows on the other two.

**Drag Gesture** set to `Mark Artifacts` turns a horizontal drag across the plot into a new period. Set to `Navigate`, a drag pans the view. The scroll wheel zooms in either mode, and switching modes keeps the current zoom.

## Copy Windows from Run

This section appears only when another run of the same session has saved periods. Pick the run in **Copy Windows from Run** and click **Load** to fill this run's periods from it, one recording site at a time. Nothing is written until you click **Save**.

Recording sites are matched by the name they were given in Label Stores. A site the other run has no periods for keeps what is currently marked, and the notification names the sites loaded and the sites left alone. When none of the names match, the page shows an error naming the sites the other run does have.

## Plot

The plot shows the selected trace with each marked period shaded. A click without a drag marks nothing. A drag that runs past either end of the recording is marked up to that end, and a notification says so.

## Period rows

Each marked period is a row below the plot with a **Start (s)** and **End (s)** bound, in seconds on the recording's clock, and a trash button that deletes the row. With no rows the page says the entire recording will be kept.

| Control | Description |
|---------|-------------|
| Start (s), End (s) | The period's bounds. The shading follows as you type, and the arrow keys move a bound by 0.1 s. Each bound is limited to the recording's span. |
| + Add Period | Adds a blank row to the selected site, for typing both bounds. |
| Apply to All Recording Sites | Replaces every other site's periods with the selected site's. |

The trace starts where **Eliminate First Few Seconds (s)** left off, so the start of the recording is the left edge of the plot. A period that reaches the left edge removes everything before its end, and a period that reaches the right edge removes everything after its start. Use this to trim one session more than the others, since **Eliminate First Few Seconds (s)** trims every session in the batch by the same amount.

## Removal Method and Save

| Control | Description | Options |
|---------|-------------|---------|
| Removal Method | How Remove Artifacts applies the periods. | `Replace with NaN` (default), `Concatenate` |
| Save | Writes every recording site's periods and the removal method for the run. | |

`Replace with NaN` keeps the trace at its original length and masks the marked samples with NaN. `Concatenate` drops the marked samples and joins what remains, which moves the kept samples onto a new timeline. A run removed with `Concatenate` cannot be exported to NWB or used for cross-correlation. See the [artifacts explainer](../../explanation/artifacts.md) for when each applies.

**Save** writes one `coordsForPreProcessing_<site>.npy` per site that has periods, holding the stretches to keep, and records the method in `GuPPyParamtersUsed.json`. A site with no periods writes no file and keeps its whole recording. Overlapping periods are merged.

Before writing anything, **Save** checks every site. A period whose start is not before its end, or that lies entirely outside the recording, stops the save with an error and nothing is written. A bound past either end of the recording is moved to that end; the row is rewritten to the saved value and a warning names each bound that moved.

Reopening the page shows the periods saved for each run.

## After Remove Artifacts

**Remove Artifacts** recomputes the control fit, z-score and dF/F of each selected run with the saved periods excluded, so it takes about as long as Step 3. Each run recomputes from the raw data, so running it again after changing the periods does not compound. If a selected run has no periods saved, it stops and names that run.

When it finishes, an **Artifact Removal** tab opens with the cleaned traces for each run, with **Run Folder** and **Recording Site** selectors. **View Results** under the sidebar button reopens it.

See [Output data model](../outputs.md#artifact-windows-and-removal) for the files these steps write and overwrite.
