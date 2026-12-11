# Remove artifacts from a recording

Some recordings contain stretches that should not reach the analysis at all, such as a
knocked patchcord, a chewing bout or an electrical transient. This guide shows how
to mark those periods and exclude them.

Two **optional** steps handle this, and they sit between *Step 3: Preprocess* and
*Step 4: PSTH Computation* in the sidebar:

- **Select Artifact Windows** marks the contaminated periods. No computation runs.
- **Remove Artifacts** applies them.

If your recordings are clean, skip both. Nothing downstream requires them.

For background on which artifacts this addresses and which are corrected
automatically, see the [artifacts explainer](../explanation/artifacts.md). Every control
on the marking page is described in the [Select Artifact Windows](../reference/pages/select-artifact-windows.md)
reference.

## Before you start

Run **Step 1: Label Stores**, **Step 2: Read Raw Data**, and **Step 3: Preprocess**
on the sessions you want to clean. The traces you mark on are the ones Step 3
produced, so both optional steps need its outputs on disk.

## Marking the periods

1. Select your session folder(s) and output run(s) on the homepage as usual.
2. Click **Select Artifact Windows**. A Select Artifact Windows tab opens beside the
   form, showing one trace of one recording site.

   ```{image} ../_static/images/select_artifact_windows_button.png
   :alt: The sidebar with the two optional artifact steps, Select Artifact Windows and Remove Artifacts, positioned between Step 3 Preprocess and Step 4 PSTH Computation
   :width: 50%
   ```

   ```{image} ../_static/images/select_artifact_windows.png
   :alt: The Select Artifact Windows page: Run Folder, Recording Site and Trace selectors and a Mark Artifacts / Navigate toggle above the signal trace, with a knocked-patchcord dropout shaded red; below it a row of start and end bounds for that period, the Add Period and Apply to All Recording Sites buttons, the Removal Method selector, and Save
   ```

3. Pick the run with **Run Folder** and the recording site to mark with **Recording Site**.
4. Drag horizontally across the trace, over the contaminated stretch. The period appears
   as a row of start and end bounds below the plot, in seconds, where you can refine it.
   Add a period for each contaminated stretch.
5. If the same artifact appears across every recording site, as a motion artifact
   usually does, click **Apply to All Recording Sites** to copy the current site's
   periods to the others. Otherwise repeat steps 3 and 4 for each site.
6. Choose the **Removal Method** (see below).
7. Click **Save**.

You are marking the periods to **remove**. Everything outside them is kept, so
marking nothing keeps the entire recording.

If another run of the same session already has periods saved, use **Copy Windows
from Run** at the top of the page to load them, so both runs exclude exactly the same
stretches. Check them against the traces, then click **Save**.

To trim more off the start of one session than **Eliminate First Few Seconds (s)**
takes from the whole batch, mark a period from the left edge of the plot.

## Choosing a removal method

**Replace with NaN** (the default) keeps the trace at its original length and
masks the marked samples with NaN, which downstream analyses treat as missing.
The recording timeline is preserved.

**Concatenate** drops the marked sections and splices the surviving ones together,
so the resulting trace is shorter than the input. This re-times the kept samples
onto a new timeline, which breaks alignment to the acquisition clock. It is
unsupported by NWB export and cannot be combined with cross-correlation. Prefer
*Replace with NaN* unless you have a specific reason not to.

## Applying the removal

1. Click **Remove Artifacts**. A progress bar below the button fills as the work runs.
2. When it finishes, an Artifact Removal tab opens showing the cleaned traces. Check
   that the marked stretches are gone.

To change the periods later, open **Select Artifact Windows** again, adjust them, save,
and click **Remove Artifacts** again. Each run recomputes from the raw data, so
removals do not compound.

## What lands on disk

Saving writes one `coordsForPreProcessing_<site>.npy` per recording site to the run
folder, holding the periods to keep. Remove Artifacts rewrites the preprocessed traces
in place. See [Output data model](../reference/outputs.md#artifact-windows-and-removal)
for the details.
