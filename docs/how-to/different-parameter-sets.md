# Run sessions that need different parameters

Most sessions in an experiment can share one set of parameters, but some need their own: a
session that opens with an artifact needs a longer **Eliminate First Few Seconds**, and a
session whose control channel was bad needs **Isosbestic Control Channel?** turned off. You can
assign parameters to each run ahead of time and then run every session through the pipeline
together, each with the parameters assigned to it.

## Three modes

The **Parameter Source** section at the top of the **Parameter Selection** card chooses which
parameters the steps run with.

- **Live From Card** is the default. Every selected run is analyzed with the values on the card,
  and each step records them in the run's `GuPPyParamtersUsed.json`.
- **Assign to Runs** saves the values on the card to the selected runs, in each run's
  `GuPPyAssignedParameters.json`. The steps are turned off in this mode.
- **Run From Assignments** analyzes every selected run with the parameters assigned to it. In
  place of its parameter widgets, the card groups the selected runs by the parameters assigned to
  them, one collapsible set each, and lists the parameters that differ between the sets. A step
  refuses to start if any selected run has no
  parameters assigned, and lists those runs.

The card returns to **Live From Card** each time GuPPy starts.

## Steps

1. **Label every session.** Run Label Stores on all your sessions. Parameters are assigned per run
   folder, so sessions that share a run name can still get different parameters. To analyze one
   session with two sets of parameters, give it two run names.
2. **Switch the card to Assign to Runs.**
3. **Assign the first set.** Set the parameters on the card, or load them from a saved
   `GuPPyAssignedParameters.json` or `GuPPyParamtersUsed.json` with the file picker. Under
   **Output Folder Selection**, select the runs that share these parameters and press **Assign to
   Selected Runs**.
4. **Assign the other sets.** Change the card, select the next group of runs, and press **Assign
   to Selected Runs** again. Repeat until every run has parameters assigned.
   **Unassign Selected Runs** removes an assignment.
5. **Check the assignments.** Switch the card to **Run From Assignments** and select all the runs.
   Each set shows its runs and the parameters that differ from the other sets, with every other
   parameter under **All Parameters**. Runs with no assignment are listed first.
6. **Run everything together.** Run Steps 2 to 5. Each run is analyzed with its assigned
   parameters, and its `GuPPyParamtersUsed.json` records them as usual.

## Combine Data and groups

Combine Data merges the sessions that share a run name, so it refuses to run when those sessions
were assigned different parameters.

Group Analysis averages results its members already computed, so it refuses a group whose members
were computed with different values of the parameters that decide what is averaged: the PSTH
window, the trial binning, the binned metrics, and how events are defined (**Use Transients as
Events?** and **Time Interval (s)**). Members that differ only in preprocessing, such as the
initial drop or the control fit, can be averaged together.

## What gets saved

```text
<output root folder>/
├── <session 1>/
│   └── output_default/
│       ├── GuPPyAssignedParameters.json    what the run should be analyzed with
│       └── GuPPyParamtersUsed.json         what it was last analyzed with
└── <session 2>/
    └── output_default/
        ├── GuPPyAssignedParameters.json
        └── GuPPyParamtersUsed.json
```

See [Output data model](../reference/outputs.md) for both files.
