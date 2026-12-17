# Run sessions that need different parameters

Sometimes a few sessions need different settings from the rest of the experiment, like a longer
initial drop for one that starts with an artifact. You can give each run its own parameters up
front, then run all the sessions through the pipeline in one go.

## Parameter Source

The **Parameter Source** section at the top of the **Parameter Selection** card has three modes:

- **Live From Card** is the default. Every selected run gets the values on the card.
- **Assign to Runs** is where you save parameters to runs. The steps are switched off while you're
  in it.
- **Run From Assignments** runs each selected run with the parameters you assigned to it. The
  card's parameter widgets are hidden in this mode, and a step won't start if any selected run is
  missing an assignment.

## Steps

1. Run Label Stores on all your sessions. Assignments belong to run folders, so two sessions can
   share a run name and still have different parameters. If you want to analyze one session two
   ways, give it two run names.
2. Switch Parameter Source to **Assign to Runs**.
3. Set up the parameters on the card, or use the file picker to load them from a
   `GuPPyAssignedParameters.json` or `GuPPyParamtersUsed.json` you saved earlier. Then select the
   runs that should use them under **Output Folder Selection** and click **Assign to Selected
   Runs**.
4. Do the same for each of the other groups of runs until every run has parameters. If you assign
   the wrong runs, select them and click **Unassign Selected Runs**.
5. Switch to **Run From Assignments** and select all your runs. The **Runs** section shows which
   runs share each set of parameters and lists any unassigned run in red. **All Parameters** shows
   every parameter side by side, with the values that differ between sets highlighted.
6. Run Steps 2 through 5, plus Remove Artifacts if you use it. Each run is analyzed with its own
   parameters, and its `GuPPyParamtersUsed.json` records what was used. GuPPy always opens in
   Live From Card, so if you restart it, switch back to Run From Assignments first.

## Combine Data and groups

Combine Data merges sessions that share a run name, so those sessions need the same assigned
parameters. GuPPy stops with an error if they don't match.

Group Analysis averages results its members already computed. These parameters have to match
across a group's members, and GuPPy stops with an error if they don't. The group uses the members'
values for them, not the card's:

- **Seconds Before 0** and **Seconds After 0**
- **Bin PSTH Trials By** and **Bin Size (min or Trials)**
- **Compute Binned Metrics?** and **Bin Width (s)**
- **Use Transients as Events?** and **Time Interval (s)**
- **Z-Score and/or ΔF/F** for the PSTH and for transients

Every other parameter from Steps 2 to 4 can differ between members, such as **Eliminate First Few
Seconds (s)**, the control fit, the filter window, the z-score method and baseline window, the peak
windows, and the transient detection settings.

Group Analysis takes its own parameters from the card: the **Significance Testing** section, and
**Window for Moving Average Filter**, which sets the shortest stretch its significance test counts.

If your analysis needs a parameter moved from one list to the other, open an
[issue](https://github.com/LernerLab/GuPPy/issues).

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
