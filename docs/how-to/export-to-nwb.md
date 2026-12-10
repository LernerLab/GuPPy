# Export a session to NWB

[NWB](https://nwb.org) is a common data format for neurophysiology, and the one
the [DANDI Archive](https://dandiarchive.org) publishes. GuPPy can package a
finished run (the raw traces, the events, and every derived result) into a
single `.nwb` file.

Two **optional** steps handle this, and they follow *Step 5: Visualization* in
the sidebar:

- **Step 6: Input Metadata** describes the hardware, the reagents and the
  subject.
- **Step 7: Export to NWB** writes the file.

If you only need GuPPy's plots and tables, skip both.

These steps cover a session whose data GuPPy read. If the same experiment also
produced electrophysiology, video, or anything else GuPPy does not ingest, see
[Beyond the GUI](#beyond-the-gui-combining-with-other-data).

For what an exported file holds and why, see
[Fiber photometry data in NWB](../explanation/nwb.md). Every control on the
metadata page, and what the export does, is described in the
[Input Metadata](../reference/pages/input-metadata.md) reference.

## Before you start

Run **Step 1: Label Stores**, **Step 2: Read Raw Data** and **Step 3:
Preprocess** on the sessions you want to export. Run **Step 4: PSTH
Computation** and **Tonic Analysis** first too if you want their results in
the file.

Select the session folder(s) and the output run(s) on the homepage before
clicking either step.

A run processed with **Combine Data?** set to true, or with artifacts removed
by `Concatenate`, cannot be exported. See
[Choosing a removal method](artifact-removal.md#choosing-a-removal-method).

## Step 6: Input Metadata

Click **Input Metadata**. An Input Metadata tab opens beside the form, with a
form for each selected session.

```{image} ../_static/images/export_to_nwb_button.png
:alt: The bottom of the sidebar showing Step 6, Input Metadata, and Step 7, Export to NWB, each with its status line, positioned below Step 5, Visualization
:width: 50%
```

1. Fill in **Core NWB Metadata**: the *Session*, *Experimenter* and *Subject*
   fields. Required fields are marked with a red asterisk.

   ```{image} ../_static/images/input_metadata.png
   :alt: The top of the NWB metadata page: the page header, the strip for reusing metadata from another session, and the Core NWB Metadata card with its Session, Experimenter and Subject sections filled in, above the Optical Hardware and Biological Reagents cards
   :width: 100%
   ```

2. Define your **Optical Hardware**. In each category, add the model first,
   then the instance in your rig that uses it.

3. Define your **Biological Reagents** in order: a **Virus**, then a **Virus
   Injection** that references it, then an **Indicator** that references the
   injection.

4. Under **Fiber Photometry Channels**, give each channel its wavelengths and
   choose its indicator, optical fiber, excitation source and photodetector.

   ```{image} ../_static/images/input_metadata_channels.png
   :alt: The Fiber Photometry Channels card showing one recording site section containing a control and a signal channel card, each with excitation and emission wavelength fields and dropdowns linking the indicator, optical fiber, excitation source and photodetector
   :width: 100%
   ```

5. Click **Build & Preview YAML**, fix anything the alert lists, then click
   **Save Metadata**. The file is saved as `nwb_metadata.yaml` in the run
   folder.

Most of the form describes your rig and your virus, so it is the same across a
cohort. Fill it in once and save, then in each remaining session load that
`nwb_metadata.yaml` with **Reuse metadata from another session** at the top of
the page, change the subject and session fields, and save again.

## Step 7: Export to NWB

Click **Export to NWB**. A progress bar below the button advances once per
session.

```{image} ../_static/images/export_to_nwb_progress.png
:alt: The bottom of the sidebar during an export, with the progress bar below the Export to NWB button partly filled
:width: 50%
```

Each session is written to its run folder as
`<session_name>_output_<run_name>.nwb`. A session that fails is skipped, and
the notification at the end names it and the reason. `guppy --export-logs`
copies the full log, with the traceback, to your desktop. See the
[Output data model](../reference/outputs.md#step-7-export-to-nwb) for the file.

## Sessions GuPPy read from an NWB file

If GuPPy analyzed a session out of an NWB file, local or on DANDI, skip Step 6:
that file already carries the metadata. Run **Step 7** directly. It writes a
copy of the source with GuPPy's outputs added, and leaves the source unchanged.

## Beyond the GUI: combining with other data

The export above handles one session's photometry: the traces GuPPy read, the
events it aligned to, and the results it computed. That covers a
photometry-only experiment.

If the same session also produced electrophysiology, behavioral video, pose
estimates, or anything else GuPPy never sees, that data belongs in the same NWB
file, since one file is meant to hold one session. GuPPy's export is built on
[NeuroConv](https://neuroconv.readthedocs.io), and the same `GuppyInterface`
behind Step 7 can be combined with NeuroConv's interfaces for every other
stream to write a single file.

- [GuPPy Fiber Photometry](https://neuroconv.readthedocs.io/en/main/conversion_examples_gallery/fiberphotometry/guppy_fp.html):
  using `GuppyInterface` and `GuppyConverter` on the outputs Step 7 exports.
- [Annotating fiber photometry metadata](https://neuroconv.readthedocs.io/en/main/how_to/annotate_fiber_photometry_metadata.html):
  the hardware chain Step 6 collects, in its native form.
- [Combining data interfaces](https://neuroconv.readthedocs.io/en/main/conversion_examples_gallery/combinations/spikeglx_and_phy.html):
  running several interfaces into one NWB file.
