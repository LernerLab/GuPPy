# Run sessions that need different parameters

Most sessions in an experiment can share one set of parameters, but some need their own: a
session that opens with an artifact needs a longer **Eliminate First Few Seconds**, and a
session whose control channel was bad needs **Isosbestic Control Channel?** turned off. GuPPy
handles this through run names. Every run folder with the same run name is analyzed with the
same parameters, so giving those sessions a different run name gives them their own parameter
set, and Steps 2 to 4 can then run over every session at once.

## How run names carry parameters

Whenever a step runs, GuPPy saves the parameters it used for each selected run name in the
output root folder, as `parameter_sets/<run name>.json`. That file is the run name's parameter
set. Which parameters a step uses then depends on how many of the selected run names already
have one:

- **At most one.** The form's parameters apply to every selected run, and become the saved set
  of every selected run name. Selecting the runs of one run name loads its set into the form, so
  this is how you view or change a parameter set.
- **Two or more.** Each run name is analyzed with its own saved set, and the form applies only
  to run names that have none yet. Selecting such runs leaves the form as it was and shows a
  notification naming the run names whose saved parameters will be used.

## Steps

1. **Prototype the shared parameters on one session.** Run Label Stores on it with a run name
   such as `default`, then select that run and run Steps 2 to 4 with the parameters you settle
   on. This saves the `default` parameter set.
2. **Prototype each exception on one session.** Run Label Stores on a session that needs
   different parameters, with a run name that says how it differs, such as `long_drop`. Select
   only that run, set its parameters in the form, and run Steps 2 to 4. This saves the
   `long_drop` parameter set.
3. **Label the remaining sessions.** Run Label Stores on every other session, giving each the
   run name of the parameter set it needs.
4. **Run everything together.** Select every session, and under **Output Folder Selection**
   select each session's run. Run Steps 2, 3 and 4. Each session is analyzed with the parameters
   of its run name, and each run folder's `GuPPyParamtersUsed.json` records the set it used.

To change a parameter set later, select only the runs of that run name, change the form, and
run the steps again on them. Runs of other run names keep their own sets.

## What gets saved

```text
<output root folder>/
├── parameter_sets/
│   ├── default.json
│   └── long_drop.json
├── <session 1>/
│   └── output_default/
└── <session 2>/
    └── output_long_drop/
```

Each `parameter_sets/<run name>.json` holds the same parameter keys as a run's
`GuPPyParamtersUsed.json`, without `removeArtifacts` and `artifactsRemovalMethod`. See
[Output data model](../reference/outputs.md) for both files.
