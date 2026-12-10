# Analyze data streamed from the DANDI Archive

Point GuPPy at a public dandiset on the [DANDI Archive](https://dandiarchive.org)
and stream the NWB assets you select straight through the pipeline. Nothing is
downloaded except GuPPy's own outputs. Follow this to reanalyze published fiber
photometry data, or to check your own dataset after uploading it. If your data is
already on disk, follow [Your First Analysis](../tutorials/first_analysis.md)
instead.

Every control on the DANDI panel is described in the
[DANDI source panel](../reference/pages/dandi-panel.md) reference.

## Choosing a dandiset and assets

In the **Input Folder Selection** card, click the **DANDI Archive** tile at its top.
The local file browser is replaced by the DANDI panel, which walks you through three
screens: a list of dandisets, one dandiset's page, and that dandiset's files.

```{image} ../_static/images/dandi_source_selection.png
:alt: The Input Folder Selection card with its DANDI Archive tile selected and the DANDI source panel below it with its search box holding the word photometry, the filter checkbox beneath it, and a table of matching dandisets
:width: 100%
```

### Finding a dandiset

1. Start from the list already on screen, which the panel fills by searching the
   archive for `photometry`. To look for something else, replace the term and
   search again, or type a six-digit Dandiset ID to go straight to one dandiset.

   ```{image} ../_static/images/dandi_catalog_search.png
   :alt: The DANDI panel's list screen, with photometry in the search box, the "Filter dandisets for GuPPy-readable fiber photometry (slow)" checkbox below it, and a sortable table of dandisets giving each one's identifier, name, species, subject count, file count and size
   :width: 100%
   ```

2. To keep only the dandisets GuPPy can read, tick **Filter dandisets for
   GuPPy-readable fiber photometry (slow)**. It reads the listed dandisets' files,
   so it can take minutes; narrow the search first.

### Reading a dandiset's page

Click a row to open that dandiset's page and decide whether the dataset is the one
you want. Click **← Back to Results** to return to the list, or **Analyze This
Dandiset** to open its files.

### Selecting the NWB files

1. Click **Scan for Fiber Photometry**. When it finishes, the tree shows only the
   files GuPPy can read.

2. Browse the subject folders and move one or more NWB files into **Selected
   files**. Each file you select becomes one session.

   ```{image} ../_static/images/dandi_asset_browser.png
   :alt: The DANDI panel's files screen for Dandiset 000971 after a scan, with a Back to dandisets link, the "Show only files GuPPy can read" checkbox ticked, a status line reading "Showing 63 of 4139 NWB asset(s) in the tree below. Scanned 4139 file(s): 63 hold fiber photometry", the surviving subject folders listed in the File Browser pane, and sub-112-283/sub-112-283_ses-FP-PS-2019-06-20T09-32-04_behavior.nwb moved into the Selected files pane
   :width: 100%
   ```

### Checking what is inside a file

1. Pick one of your selected files in **File to Preview** and click **Preview
   Selected File**.

   ```{image} ../_static/images/dandi_dataset_preview.png
   :alt: The preview of sub-112-283_ses-FP-PS-2019-06-20T09-32-04_behavior.nwb, listing one response series of 4 channels at 1017.25 Hz over 61.6 minutes, the session's event objects and subject, a table of four channels giving their brain regions, indicator and wavelengths, and an overlay plotting the first 60 seconds of all four channels
   :width: 100%
   ```

2. Check the summary, the channel table and the traces to decide whether the file
   is worth analyzing. Note each channel's **Store name** and **Suggested label**;
   you will need them in Step 1.

3. Click **Hide Preview** when you are done with it.

### Choosing the output root folder

Set the **Output Root Folder** in the **Root Folder Selection** card, if you have
not already. GuPPy creates one session folder per selected asset inside it; see
[Root Folder Selection](../reference/parameters.md#root-folder-selection).

## Labeling the streamed stores

Run **Step 1: Label Stores** as you would for local data; the page behaves
exactly as in
[Step 1 of the tutorial](../tutorials/first_analysis.md#step-1-label-your-channels).

The store names come from inside the NWB file. Map each one onto its label using
the channel table from the preview. For
`sub-112-283_ses-FP-PS-2019-06-20T09-32-04_behavior.nwb` in dandiset `000971`, a
two-site recording, that gives:

| Store | Label |
|-------|-------|
| `fiber_photometry_response_series_0` | `signal_DMS` |
| `fiber_photometry_response_series_1` | `control_DMS` |
| `fiber_photometry_response_series_2` | `signal_DLS` |
| `fiber_photometry_response_series_3` | `control_DLS` |
| `left_nose_poke_times` | `LeftNosePoke` |

## Running the rest of the pipeline

Run Steps 2 to 5 as in local mode. **Step 2: Read Raw Data** is the only one that
touches the network, writing each store into the run folder as it streams. Steps 3
to 5 read the local files Step 2 wrote, so they run offline.

After Step 2 the sessions are ordinary local folders, so group analysis and
**Combine Data?** apply normally. See [Output data model](../reference/outputs.md)
for the files each step writes.
