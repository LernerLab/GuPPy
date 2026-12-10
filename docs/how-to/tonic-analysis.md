# Measure tonic signal levels across a session

Some experiments ask what the signal level *is* during each phase of a session,
such as a drug injected partway through, an optogenetic manipulation held for
minutes, or a state change scored from behavior. This guide shows how to name those
phases and get the mean z-score and ΔF/F of each.

One **optional** step handles this, and it sits between *Remove Artifacts* and
*Step 4: PSTH Computation* in the sidebar:

- **Tonic Analysis** names the epoch windows and averages the traces over them.

If your question is event-triggered, skip it. PSTH computation is unaffected, and
nothing downstream requires it. Every control on the page and on its results tab is
described in the [Tonic Analysis](../reference/pages/tonic-analysis.md) reference.

## Before you start

Tonic analysis averages the traces Step 3 produces, so run the pipeline up to that
point first:

1. Run **Step 1: Label Stores** and **Step 2: Read Raw Data** on the sessions you
   want to measure.
2. If the signal steps partway through, as after a drug injection, set **Control Fit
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

3. Pick the run with **Run Folder** and the recording site to measure with **Recording Site**.
4. Click **+ Add Epoch** and enter a **Label** for the phase along with its start and
   end time in seconds. Add an epoch for each phase. For a session with an injection
   at 60 s and the drug clearing from 120 s, three equal windows placed clear of both
   transitions might read:

   | Label | Start (s) | End (s) |
   |------------|-----|-----|
   | `baseline` | 10  | 50  |
   | `drug`     | 70  | 110 |
   | `washout`  | 138 | 178 |

5. If the manipulation reaches every recording site at the same time, click **Apply
   to All Recording Sites** to copy the current site's epochs to the others. Otherwise
   repeat steps 3 and 4 for each site.
6. Click **Save**. This computes and stores each epoch's means.

## Choosing epoch bounds

Each epoch's value is the plain mean of the samples inside its window, so place the
windows over the flat stretches and keep the transitions out. A window that spans a
washout ramp averages the ramp.

Windows of equal duration compare most cleanly. They may leave gaps, and they need
not cover the whole session.

## Reading the results

1. Run **Step 5: Visualization** and open the **Tonic** tab.
2. Choose the **Baseline Epoch** the others are measured against. The bars show each
   epoch's change from it, and the table gives the absolute means alongside the
   differences.

```{image} ../_static/images/tonic_results.png
:alt: The Tonic tab of the visualization: Recording Site and Baseline Epoch selectors above two bar panels, Delta Mean Z-Score and Delta Mean delta F over F, each showing the baseline epoch at zero with the drug and washout epochs raised above the dashed no-change line
```

To change the epochs later, open **Tonic Analysis** again, adjust them and save. Save
again too after re-running Step 3 or **Remove Artifacts**, so the stored means match
the current traces. For the files the step writes, see
[Output data model](../reference/outputs.md#tonic-analysis).
