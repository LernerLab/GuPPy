# Tonic Analysis

Names epoch windows in a recording and averages the z-score and ΔF/F over each one. **Save** writes the windows and the means in one go, with no further step to run. The results appear on the **Tonic** tab of **Step 5: Visualization**. For the task from start to finish, see [Measure tonic signal levels across a session](../../how-to/tonic-analysis.md).

The page opens as a tab beside the homepage when you click **Tonic Analysis** in the sidebar, between **Remove Artifacts** and **Step 4: PSTH Computation**. It needs Step 3's outputs in each selected run; if a run has none, the page does not open and an error names that run.

```{image} ../../_static/images/tonic_analysis.png
:alt: The Tonic Analysis page: Run Folder and Recording Site selectors above the Z-Score and delta F over F traces of a bolus-injection recording, with the baseline, drug, and washout windows shaded in their own colors; below them one row per epoch giving its label, start, and end, the Add Epoch and Apply to All Recording Sites buttons, and Save
```

## Toolbar

| Control | Description | Options |
|---------|-------------|---------|
| Run Folder | The run whose traces are shown and whose epochs are saved. | the runs selected under **Output Folder Selection** |
| Recording Site | The recording site whose epochs you are editing. | the run's recording sites |

**Run Folder** names each run by its path below the deepest folder the selected runs share. Switching runs reloads the page from what is saved on disk, so unsaved edits to the previous run are lost.

## Plot

The selected site's z-score and ΔF/F traces, stacked on a shared time axis, with each epoch's window shaded in that epoch's color. The shading follows the rows as you type.

## Epoch rows

Each epoch is a row below the plot with a **Label**, a **Start (s)** and an **End (s)**, in seconds on the recording's clock, and a trash button that deletes the row. With no rows the page says the recording site will not appear in the results.

| Control | Description |
|---------|-------------|
| Label | The epoch's name. It identifies the epoch on the results bars, in the results table and in **Baseline Epoch**. |
| Start (s), End (s) | The window's bounds. The arrow keys move a bound by 0.1 s, and each bound is limited to the recording's span. |
| + Add Epoch | Adds a blank row to the selected site. |
| Apply to All Recording Sites | Replaces every other site's epochs with the selected site's. Rows with a blank bound are not copied. |

Give each epoch at a site a distinct label. Group Analysis requires every member run to use the same labels at each recording site.

## Save

Writes the epochs of every recording site in the selected run, and each epoch's mean z-score and mean ΔF/F. The means are taken from the traces the page loaded for that run, so a run whose Step 3 or **Remove Artifacts** outputs changed afterward needs the page reopened and saved again.

Each epoch's mean is the mean of the samples inside its window. A window that runs past either end of the recording averages the samples it covers, and samples set to NaN by **Remove Artifacts** are left out.

Before writing anything, **Save** checks every site. An epoch whose start is not before its end, or whose window lies entirely outside the recording, stops the save with an error and nothing is written. Rows with a blank bound are skipped. A site with no epochs has its saved epochs and means deleted, which drops it from the results.

Reopening the page shows the epochs saved for each run. See [Output data model](../outputs.md#tonic-analysis) for the files **Save** writes.

## Results

**Step 5: Visualization** shows the saved means on its **Tonic** tab. A run with no saved epochs shows a short note there. A run with no PSTH results, such as a session recorded without behavioral events, shows only those of the **Tonic**, **Binned** and **Covariates** tabs that hold results.

```{image} ../../_static/images/tonic_results.png
:alt: The Tonic tab of the visualization: Recording Site and Baseline Epoch selectors above two bar panels, Delta Mean Z-Score and Delta Mean delta F over F, each showing the baseline epoch at zero with the drug and washout epochs raised above the dashed no-change line
```

| Control | Description | Options |
|---------|-------------|---------|
| Output Folder | The output folder whose results are shown. Shown when more than one output folder is selected. | the selected output folders |
| Recording Site | The recording site whose results are shown. | the sites with saved means |
| Baseline Epoch | The epoch the others are measured against. | the site's epoch labels; defaults to the first |

The two bar panels, **Δ Mean Z-Score** and **Δ Mean ΔF/F**, show each epoch's mean minus the baseline epoch's, so the baseline sits at zero. A dashed line marks zero. Below them, the traces show the saved windows shaded. The table lists each epoch's `mean_zscore` and `mean_dff` and their differences from the baseline, `diff_zscore` and `diff_dff`. Changing **Baseline Epoch** or **Recording Site** redraws the bars and the difference columns; the absolute means do not change with the baseline.
