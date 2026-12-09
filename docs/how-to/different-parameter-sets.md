# Run sessions that need different parameters

Most sessions in an experiment can share one set of parameters, but some need their own: a
session that opens with an artifact needs a longer **Eliminate First Few Seconds**, and a
session whose control channel was bad needs **Isosbestic Control Channel?** turned off. You can
assign parameters to each run ahead of time and then run every session through the pipeline
together, each with the parameters assigned to it.

## Two modes

The top of the **Parameter Selection** card chooses which parameters the steps run with.

- **This Card** is the default. Every selected run is analyzed with the values on the card, and
  each step records them in the run's `GuPPyParamtersUsed.json`.
- **Assigned to Each Run** analyzes every selected run with the parameters assigned to it, saved
  in the run's `GuPPyAssignedParameters.json`. The values on the card are used only to make
  assignments. A step refuses to start if any selected run has no parameters assigned, and lists
  those runs.

The card returns to **This Card** each time GuPPy starts.

## Steps

1. **Label every session.** Run Label Stores on all your sessions. Parameters are assigned per run
   folder, so sessions that share a run name can still get different parameters. To analyze one
   session with two sets of parameters, give it two run names.
2. **Switch the card to Assigned to Each Run.** The **Assign to Selected Runs** and **Unassign
   Selected Runs** buttons appear.
3. **Assign the first set.** Under **Output Folder Selection**, select the runs that share a set
   of parameters. Set those parameters on the card and press **Assign to Selected Runs**.
4. **Assign the other sets.** Select the next group of runs, change the card, and press **Assign
   to Selected Runs** again. Repeat until every run has parameters assigned.
5. **Run everything together.** Select all the runs and run Steps 2 to 5. Each run is analyzed
   with its assigned parameters, and its `GuPPyParamtersUsed.json` records them as usual.

Selecting runs that were assigned the same parameters loads those parameters into the card, so you
can check what a run will use before running it. To change a run's parameters, select it, change
the card, and assign again. **Unassign Selected Runs** removes the assignment.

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
