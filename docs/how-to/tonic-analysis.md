# Measure tonic signal levels across a session

Some experiments ask what the signal level *is* during each phase of a session
rather than how it responds to an event — a drug injected partway through, an
optogenetic manipulation held for minutes, a state change scored from behavior.
This guide shows how to name those phases and get the mean z-score and ΔF/F of each.

One **optional** step handles this, and it sits between *Remove Artifacts* and
*Step 4: PSTH Computation* in the sidebar:

- **Tonic Analysis** — name the epoch windows and average the traces over them.

If your question is event-triggered, skip it. PSTH computation is unaffected, and
nothing downstream requires it.

## Before you start

Tonic analysis averages the traces Step 3 produces, so run the pipeline up to that
point first:

1. Run **Step 1: Label Stores** and **Step 2: Read Raw Data** on the sessions you
   want to measure.
2. If the signal steps partway through — a drug injection, say — set **Control Fit
   Window** to `Baseline Epoch` and give it a window from before the change. A
   full-trace fit treats the step as part of the control-to-signal relationship and
   absorbs most of it, leaving little for the epoch means to measure. See the
   [parameters reference](../reference/parameters.md).
3. Run **Step 3: Preprocess**.
4. If the recording also needs artifact removal, run **Select Artifact Windows** and
   **Remove Artifacts**.

## Defining the epochs

1. Select your session folder(s) and output run(s) on the homepage as usual.
2. Click **Tonic Analysis**. A Tonic Analysis tab opens beside the form, showing the z-score
   and ΔF/F traces for one recording site on a shared time axis.

   ```{image} ../_static/images/tonic_analysis_button.png
   :alt: The sidebar with the optional Tonic Analysis step positioned between Remove Artifacts and Step 4 PSTH Computation
   :width: 50%
   ```

   ```{image} ../_static/images/tonic_analysis.png
   :alt: The Tonic Analysis page: Run Folder and Recording Site selectors above the Z-Score and delta F over F traces of a bolus-injection recording, with the baseline, drug, and washout windows shaded in their own colors; below them one row per epoch giving its label, start, and end, the Add Epoch and Apply to All Recording Sites buttons, and Save
   ```

3. Pick the run with the **Run Folder** selector and the recording site you want to
   measure with the **Recording Site** selector.
4. Click **+ Add Epoch** and enter a **Label** for the phase along with its start and
   end time, in **seconds**. The shaded spans on the traces update as you type, and
   the arrow keys nudge a bound by 0.1 s at a time.

   Add an epoch for each phase and give each one a distinct label; the trash button
   on a row deletes it. For a session with an injection at 60 s and the drug clearing
   from 120 s, three equal windows placed clear of both transitions might read:

   | Label | Start (s) | End (s) |
   |------------|-----|-----|
   | `baseline` | 10  | 50  |
   | `drug`     | 70  | 110 |
   | `washout`  | 138 | 178 |

5. If the manipulation reaches every recording site at the same time, click **Apply
   to All Recording Sites** to copy the current site's epochs to the others.
6. Click **Save**.

## Using the same epochs for every session

When every session in an experiment follows the same protocol, define the epochs once
and copy them to the rest:

1. Select all of the sessions and runs on the homepage, then click **Tonic Analysis**.
2. Define the epochs on one run as above.
3. Click **Save to All Runs**. The button appears when more than one run is selected.

This saves the current run and writes each recording site's epochs to the site of the
same name in every other selected run, replacing whatever epochs that site had. A site
with no epochs here has its saved epochs removed in the other runs too. Sites that only
the other runs record are left as they are, and a run that shares no recording site
with the current one is skipped. Skipped runs are listed in a box below the Save buttons,
alongside the recording sites they were matched against.

Each run's means are computed from that run's own traces. Every window is checked
against every run's recording before anything is written, so if a window falls outside
one session's recording, the error names that run and no run is changed.

The labels you type are the identifiers you see in the results: on the bar chart, in
the table, and in the baseline selector.

## Choosing epoch bounds

Each epoch's value is the plain mean of the samples inside its window, so place the
windows over the flat stretches and keep the transitions out. A window that spans a
washout ramp averages the ramp.

Windows of equal duration compare most cleanly. They may leave gaps, and they need
not cover the whole session.

A window that overhangs the start or end of the recording is accepted and clamped to
the samples available. Samples masked as NaN by artifact removal are left out of the
mean.

## Reading the results

Run **Step 5: Visualization** and open the **Tonic** tab. A run with no saved epochs
shows a short note in its place. A run without behavioral events, such as an injection
session recorded with no TTLs, has no PSTH to show, so its dashboard leaves out the PSTH,
Heat Map and Significance tabs and shows only those of the Tonic, Binned and Covariates
tabs that hold results.

**Baseline Epoch** picks which of your epochs the others are measured against.

The two bar panels, **Δ Mean Z-Score** and **Δ Mean ΔF/F**, show each epoch's change
from that baseline. The baseline epoch sits at zero by definition; the dashed line marks no
change, so bars above it rose relative to baseline and bars below it fell.

```{image} ../_static/images/tonic_results.png
:alt: The Tonic tab of the visualization: Recording Site and Baseline Epoch selectors above two bar panels, Delta Mean Z-Score and Delta Mean delta F over F, each showing the baseline epoch at zero with the drug and washout epochs raised above the dashed no-change line
```

Below the bars, the traces show the analysed windows shaded, and the table gives the
absolute means (`mean_zscore`, `mean_dff`) alongside the differences (`diff_zscore`,
`diff_dff`).

Changing **Baseline Epoch** re-bases the bars and the two difference columns. The
absolute means do not move.

## Adjusting the epochs

Tonic Analysis is re-runnable. Open it again, change the epochs, and save. Clearing
a recording site's rows and saving drops that site from the results. To adjust a single
session that differs from the protocol, pick its run, edit it, and click **Save** so
the other runs keep their epochs.

The means are computed when you save, from the traces the page loaded when it
opened. If you re-run Step 3 or **Remove Artifacts** afterwards, open the page and
save again so the stored means match the current traces.

## What lands on disk

Per recording site with at least one epoch window, in the output run folder:

| File | Contents |
|------|----------|
| `tonic_epochs_<site>.csv` | The epoch windows: `label`, `start`, `end` |
| `tonic_<site>.h5` | Each epoch's `mean_zscore` and `mean_dff`, indexed by label |

Both are rewritten each time you save. See [Output data model](../reference/outputs.md)
for how they sit alongside the rest of a run folder.
