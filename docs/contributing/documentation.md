# Writing documentation

The docs follow the [Diátaxis](https://diataxis.fr/) split into tutorials, how-to guides, explanation and reference. Each kind of material has one home, so a page stays focused on what its reader came for.

**Tutorials** (`docs/tutorials/`) walk a new user through a complete workflow on sample data, start to finish. They cover the steps in order and leave out options the workflow does not use.

**How-to guides** (`docs/how-to/`) take a reader who knows what they want through the major steps of one task. Each step names the control to use and what to do with it. Everything else a page offers (every control, edge case, message, default and rule) goes in the page's reference entry, and the guide links to it once.

**Explanation** (`docs/explanation/`) covers the science and the reasoning behind the analysis: why a method works and when to choose it.

**Reference** (`docs/reference/`) holds lookup material:

- [`parameters.md`](../reference/parameters.md): every parameter on the homepage.
- [`outputs.md`](../reference/outputs.md): every file GuPPy writes.
- [`glossary.md`](../reference/glossary.md): the vocabulary for GuPPy's data entities.
- [`pages/`](../reference/pages/index.md): one entry per page of the app, control by control.

When a change adds or alters a page, update its entry in `reference/pages/`. Touch a how-to guide or tutorial only when the steps of its task change.
