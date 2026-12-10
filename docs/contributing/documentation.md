# Writing documentation

The docs follow [Diátaxis](https://diataxis.fr/), which splits them into tutorials, how-to guides, explanation and reference.

**Tutorials** (`docs/tutorials/`) walk a new user through a complete workflow on sample data. They follow the workflow in order and skip the options it doesn't use.

**How-to guides** (`docs/how-to/`) list the main steps of one task for a reader who already knows what they want to do. Each step says which control to use. The rest of a page's controls, defaults, messages and edge cases belong in that page's reference entry, which the guide links to once.

**Explanation** (`docs/explanation/`) covers the science and the reasoning behind the analysis, such as why a method works and when to use it.

**Reference** (`docs/reference/`) is where a reader looks up details, such as what a parameter or a control on a page does.

When a change adds or alters a page of the app, update that page's entry in `reference/pages/`. Edit a how-to guide or tutorial only if the steps of its task change.
