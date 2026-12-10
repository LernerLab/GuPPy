# Visualization

Shows the results of Step 4, Tonic Analysis and Group Analysis for the selected runs and groups. The page opens as a tab beside the homepage when you click **Open Visualization** in the sidebar, under **Step 5: Visualization**. It covers every run selected under **Output Folder Selection** and every group selected under **Group Output Folder Selection**. The tab's name ends with the output folder's name, or with `<number> Output Folders` when there are several.

An output folder with nothing to show is left off the page, and the terminal logs a warning naming it. When none of the selected folders has anything to show, the page does not open and an error notification names the folders.

The View Results pages that open after Steps 2 to 4 are described under [Step results pages](#step-results-pages).

```{image} ../../_static/images/03_visualization.png
:alt: GuPPy's Visualization page showing the PSTH tab with the RewardPort event selected
```

## Output Folder

With two or more output folders, each tab's toolbar starts with an **Output Folder** dropdown that chooses which folder's results the page shows. Each folder is named by its path below the deepest folder the selected folders share.

Choosing another folder keeps the open tab, the **Metric**, the **Event** of the Single-Event PSTH and of the heat map, and the **View**, when the new folder offers them.

## Tabs

| Tab | Shows | Shown when |
|-----|-------|------------|
| PSTH | The peri-event traces of each event. | The folder has PSTH results. |
| Heat Map | Every trial of one event, one row per trial. | The folder has PSTH results. |
| Tonic | Each tonic epoch's mean signal against a baseline epoch. | Always with PSTH results; otherwise when the folder has Tonic Analysis results. |
| Binned | One metric per time bin under the trace. | Always with PSTH results; otherwise when the folder has binned metrics. |
| Covariates | A behavioral covariate against a binned metric. | Always with PSTH results; otherwise when the folder has covariate correlations. |
| Significance | Where a PSTH, or the difference of two, departs from zero. | The folder has PSTH results. |
| Across Runs | One event's mean PSTH from several output folders. | Two or more of the selected folders have PSTH results. |

A tab with no results for the folder shows a short note in place of its plots.

## PSTH tab

### Display Settings

These apply to every plot on the tab.

| Control | Description | Options |
|---------|-------------|---------|
| Metric | The metric the PSTH and Heat Map tabs show. It also labels the y axis. | the metrics Step 4 wrote complete results for: `Z-Score`, `ΔF/F` |
| Saved Width | Width in pixels of a figure saved with **Save As…**. On screen, each plot spans its card. | `100` to `5000` in steps of 100; default `1000` |
| Height | Height in pixels of each plot, on screen and saved. | `100` to `5000` in steps of 100; default `300` |
| Style | **Hide Minor Ticks** removes the minor tick marks between axis numbers. | off by default |

Changing **Metric** reloads the PSTH and Heat Map tabs. The other tabs are unchanged.

### Single-Event PSTH

The mean, or every trial, of one event.

| Control | Description | Options |
|---------|-------------|---------|
| Event | The event to plot. | each event at each recording site, as in `RewardPort_A`, plus each cross-correlation result when Step 4 computed them |
| View | What of the event to draw. | `mean` (default), `All`, and one `bin_(...)` entry per trial bin when **Bin Size (min or Trials)** is above `0` |
| Trace Color | Color of the trace and its standard error band. | |
| X Range, Y Range | The axis bounds. | X starts at the PSTH window |
| Save Plot | Saves the plot. | |

`mean` and the bin entries draw the average with its standard error band. `All` draws every trial as a density image with the mean over it.

### Multi-Event Comparison

The mean trace of each chosen event, overlaid, each with its standard error band.

| Control | Description | Options |
|---------|-------------|---------|
| Events | Side panel. The events to overlay, moved into the right-hand list. | every event, and each event's trial bins; the first event at start |
| Palette | The colors given to the events, in the order chosen. | `GuPPy` (default), `Category10`, `Category20`, `Colorblind`, `Dark2`, `Set1` |
| Colors | Opens a color picker for each chosen event, and **Reset to Palette**, which clears the picked colors. | |
| X Range, Y Range | The axis bounds. | |
| Save Plot | Saves the plot. | |

### Selected Trials

Chosen trials of the Single-Event PSTH's event.

| Control | Description | Options |
|---------|-------------|---------|
| Trials | Side panel. The trials to draw, moved into the right-hand list. Each reads as its number and event time, as in `3 · 113.40 s`; in a group, the run it averages. | the first trial at start |
| Show | Draws the trials, the mean of the chosen trials with its standard error band, or both. With neither checked, the trials are drawn. | `Mean`, `Just Trials` (default) |
| Mean Color | Color of the mean when the trials are also drawn. Drawn alone, the mean takes the **Trace Color**. | default black |
| X Range, Y Range | The axis bounds. | |
| Save Plot | Saves the plot. | |

### Controls shared by every plot

**X Range** and **Y Range** each hold a low and a high bound. Typing a bound moves the plot, and zooming or panning the plot updates the bounds. The y range fits the data again whenever the plot's event, view or trials change.

**Save Plot** holds a format menu, `png` (default) or `svg`, and a **Save As…** button that downloads the plot through the browser. The file is drawn at **Saved Width** by **Height** with the current axis ranges, and is named after the plot, as in `psth.png`. Saving needs Google Chrome. If the plot cannot be drawn, an error notification gives the reason. With no events or trials chosen, a warning says there is nothing to save.

A side panel can be dragged wider by the handle between it and the plot. The button on the handle hides the panel and shows it again.

## Heat Map tab

### Display Settings

These apply to the heat map.

| Control | Description | Options |
|---------|-------------|---------|
| Metric | Same as on the PSTH tab. | |
| Saved Width | Width in pixels of the saved heat map. | `100` to `5000` in steps of 100; default `1000` |
| Height | Height in pixels of the heat map, on screen and saved. | `100` to `5000` in steps of 100; default `600` |
| Style | **Hide Minor Ticks**, **Ticks Inside** (tick marks point into the plot) and **Hide Top/Right Border**. | all off by default |

### Trial Heat Map

One row per trial of the chosen event, the first trial at the top, colored by the metric.

| Control | Description | Options |
|---------|-------------|---------|
| Event | The event to plot. | each event at each recording site |
| Color Map | The colors of the heat map. | `plasma` (default), `plasma_r`, `magma`, `magma_r`, `inferno`, `inferno_r`, `viridis`, `viridis_r`, then every other Matplotlib color map |
| X Range | The time axis bounds. | starts at the PSTH window |
| Color Scale | The values at the two ends of the color bar. Fits the data again when the event or trials change. | |
| Save Plot | Saves the heat map, as on the PSTH tab. | |
| Trials | Side panel. The trials to draw, or `All`. Chosen trials are drawn in trial order and numbered from 1. | `All` (default), each trial |

When the rows are too short to label each one, the trial axis labels every few trials.

## Tonic tab

| Control | Description | Options |
|---------|-------------|---------|
| Recording Site | The site whose results are shown. | the sites with Tonic Analysis results |
| Baseline Epoch | The epoch the others are measured against. | the site's epochs; the first by default |

Two bar charts, **Δ Mean Z-Score** and **Δ Mean ΔF/F**, show each epoch's change from the baseline epoch, which sits at zero. A dashed line marks no change. Below them, the z-score and ΔF/F traces show each epoch's window shaded, and a table gives each epoch's `mean_zscore`, `mean_dff`, `diff_zscore` and `diff_dff`. Changing **Baseline Epoch** changes the bars and the two `diff_` columns.

## Binned tab

| Control | Description | Options |
|---------|-------------|---------|
| Recording Site | The site whose binned metrics are shown. | the sites with binned metrics |
| Metric | The binned metric to plot. | those the site has: `Mean Z-Score`, `Mean ΔF/F`, `Transient Count (Z-Score)`, `Transient Count (ΔF/F)` |

The plot shows the trace the metric was computed from, with the metric's value in each bin below it.

## Covariates tab

```{image} ../../_static/images/covariate_correlations.png
:alt: The Covariates tab: Recording Site, Metric and Covariate selectors above four stacked panels - the photometry trace, its per-bin metric, the raw akinesia scores, and their per-bin means - then a scatter of the metric against akinesia with a least-squares line through it, titled with the Pearson r and bin count, and the table of every metric-covariate pair
```

| Control | Description | Options |
|---------|-------------|---------|
| Recording Site | The site whose correlations are shown. | the sites with covariate correlations |
| Metric | The binned metric to compare. | the binned metrics the site has |
| Covariate | The behavioral covariate to compare. | the covariates the site was correlated against |

Four panels share one time axis: the photometry trace, the metric in each bin, the covariate as scored, and the covariate's mean in each bin. Below them, a scatter plots one point per bin with the least-squares line, titled with the recording site, the Pearson r and the number of bins. A table lists every metric and covariate pair for the site, with `pearson_r`, `spearman_rho` and `n_bins`.

## Significance tab

| Control | Description | Options |
|---------|-------------|---------|
| Comparison | The comparison to plot. | each comparison in the folder's `psth_significance_output/`, named `<event>_<site>_<metric>_<site>` for a test against zero and `<event>_vs_<event>_<site>_<metric>_<site>` for a difference |

A caption names the comparison and how many trials or session averages each side resampled. For a difference, positive values mean the first event is larger. The plot draws the mean PSTH, or the difference of means, with its confidence band, and marks the stretches where the band excludes zero with a bar along the top.

## Across Runs tab

The mean PSTH of one event in each chosen output folder, each with its standard error band.

| Control | Description | Options |
|---------|-------------|---------|
| Metric | The metric to plot. | the metrics any of the folders has |
| Event | The event to plot. | each event at each recording site found in any folder |
| Layout | How the folders are drawn. | `Overlay` (default), one plot with a legend; `Side by Side`, one panel per folder, three to a row |
| Palette | The colors given to the folders, in the order chosen. | `GuPPy` (default), `Category10`, `Category20`, `Colorblind`, `Dark2`, `Set1` |
| Output Folders | Side panel. The folders to draw, moved into the right-hand list. | the folders that hold the event; all of them at first |

Changing **Event** keeps each chosen folder that holds the new event.

## Step results pages

Each of these opens as a tab beside the homepage when its step finishes, and the step's **View Results** link in the sidebar opens it again. Each page has a **Run Folder** dropdown, naming runs as the Output Folder dropdown does. On the Raw Data and Preprocessing pages, zooming or panning one panel moves the others.

### Raw Data

Opens after **Read Raw Data** (Step 2).

| Control | Description |
|---------|-------------|
| Recording Site | The site whose control and signal channels are shown. |
| Events | One checkbox per event store, all checked at first. Shown when the run has events. |

The control and signal channels are stacked as recorded, with time in seconds from the run's first sample. Below them, an Events raster gives each checked event a row of ticks at its times. Behavioral covariates are left out.

```{image} ../../_static/images/04b_raw_data_view.png
:alt: Raw Data results tab after Read Raw Data, showing the Control (A) and Signal (A) traces stacked on a shared time axis above an Events raster with a row of RewardPort ticks
```

### Preprocessing

Opens after **Preprocess** (Step 3). **Recording Site** chooses the site. Five traces are stacked: control, signal, signal with the fitted control, z-score and ΔF/F.

### Artifact Removal

Opens after **Remove Artifacts**. It shows the same five traces as the Preprocessing page, recomputed with the marked periods removed.

### Transient Peaks

Opens after **PSTH Computation** (Step 4).

| Control | Description |
|---------|-------------|
| Trace | The z-score or ΔF/F trace of one recording site, as in `Z-Score (A)`. Which metrics are offered follows **Z-Score and/or ΔF/F (Transients)**. |

Each detected transient peak is marked in red on the trace. Choosing another run keeps the same trace when that run has it.
