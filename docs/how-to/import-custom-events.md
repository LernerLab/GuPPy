# Import custom events

GuPPy can align analyses to behavioral events you derived outside the
acquisition system, such as movement onsets thresholded from a velocity
trace or events scored by hand from video. This guide shows the two ways to
bring those timestamps in. Both produce a GuPPy-compatible event CSV in the
session folder that appears as a selectable store on the Label Stores page.

This is an **optional** step. If all the events you care about are already in
the recording, skip it.

## Put event times on the recording's clock

Event times are in seconds, on the same clock GuPPy uses for the recording. Which
clock that is depends on the acquisition format:

- TDT: seconds from the start of the recording, so the first sample is at `0`.
- Every other format: the clock the acquisition system wrote, which often does not
  start at zero. A Neurophotometrics session might report its first sample at
  `53116.2` seconds.

Times measured from the start of the session, such as elapsed time in a video
started together with the photometry, need the recording's first timestamp added to
each one before you import them. Step 3 records that value as `recordingStart` in
each run's `timeCorrection_<site>.hdf5` (see
[Output data model](../reference/outputs.md)). For a Neurophotometrics session you
can also read it from the first row of the timestamp column in the photometry CSV,
divided by 1000 if that column is in milliseconds.

If Step 4 stops with an error saying an event store "spans" a range where "Every
trial would be empty", the event times and the signal are on different clocks. The
message prints both ranges, so you can compare them directly.

## Option 1: Paste timestamps in the GUI

Use this when you have a list of event times at hand, such as a column copied from
a spreadsheet. Every control on the page is described in the
[Import Custom Events](../reference/pages/import-custom-events.md) reference.

1. Select your session folder(s) on the homepage as usual.
2. Click **Import Custom Events**, above *Step 1: Label Stores* in the sidebar. An
   Import Custom Events tab opens beside the form, with a tab for each selected
   session.

   ```{image} ../_static/images/import_custom_events_button.png
   :alt: The sidebar with the optional Import Custom Events button positioned above Step 1, Label Stores
   :width: 50%
   ```

3. In each session's tab, enter the event's name under **Event Name** and paste its
   timestamps under **Timestamps (s)**. Click **Add Event** for each further event.

   ```{image} ../_static/images/import_custom_events.png
   :alt: The Import Custom Events page with event rows under Event Name and Timestamps (s) headings, each with a name field, a paste box of one-per-row timestamps and a delete button, above the Add Event button, the overwrite checkbox and Save
   :width: 100%
   ```

4. Click **Save**. To replace an event imported earlier, tick **Overwrite existing
   events with the same name** first.
5. Open the **Label Stores** page: each imported event now appears as a store
   named after what you typed, ready to label like any other.

## Option 2: Build the CSV yourself

Use this when your data lives in a format GuPPy doesn't read directly (a
tracking-software export, an Excel workbook, a custom analysis output). Convert
it to the GuPPy-compatible event CSV yourself and drop the file into the session
folder.

The format is deliberately minimal:

- A single column with the header `timestamps` (matched case-insensitively, so
  `Timestamps` or `TIMESTAMPS` work too).
- One event time per row, in **seconds**, on the recording's clock (see
  [Put event times on the recording's clock](#put-event-times-on-the-recordings-clock)).
- The **file name** (minus `.csv`) becomes the event/store name.

For example, `movement_onset.csv`:

```text
timestamps
0.5
1.5
2.5
```

Place that file in the session folder. GuPPy detects it automatically, with no
configuration needed, and it shows up as a store named `movement_onset` the
next time you open the Label Stores page.
