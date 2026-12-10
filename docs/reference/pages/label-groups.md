# Label Groups

Defines a group: a name, the directory it is written to, and the output runs it averages. The page computes nothing; the **Group Analysis** button in the sidebar does the averaging. For the task from start to finish, see [Average results across sessions](../../how-to/group-analysis.md).

The page opens as a tab beside the homepage when you click **Label Groups** in the sidebar, after **Step 4: PSTH Computation**. It needs no runs or groups selected on the homepage. Its file browsers start in the output root folder, or in the input root folder when no output root is set.

```{image} ../../_static/images/label_groups_page.png
:alt: The Label Groups page: the mode menu at the top, the Member Runs to Average browser on the left, the Group Name field and destination browser on the right, and the Save Group Definition button with the Group Directory field below
```

## Mode

| Control | Description | Options |
|---------|-------------|---------|
| Create a New Group or Edit an Existing One? | Chooses what section 2 of the page shows. | `create_new_group` (default), `edit_existing_group` |

`create_new_group` shows **2 · Where Does the Group Go?**. `edit_existing_group` replaces it with **2 · Which Group Are You Editing?**. The member browser stays the same in both modes.

## 1 · What Goes into the Group?

| Control | Description |
|---------|-------------|
| Member Runs to Average | A file browser. The run folders moved to its **Selected files** list become the group's members, in that order. |

The members may sit under different parent directories. Their order is the averaging order, so column *n* of a group PSTH comes from member *n*.

## 2 · Where Does the Group Go?

Shown in `create_new_group` mode.

| Control | Description |
|---------|-------------|
| Group Name | The group's name. The directory is named `<name>_group`. |
| Destination Directory for the New Group | A file browser. Select exactly one directory to hold the group. |

A name may not be empty, start or end with whitespace, or contain `/`, `\`, `:`, `..`, `_output_` or `_group`.

If `<name>_group` already exists in the destination, saving replaces its members.

## 2 · Which Group Are You Editing?

Shown in `edit_existing_group` mode.

| Control | Description |
|---------|-------------|
| Group Directory to Edit | A file browser. Select one `<name>_group` directory. Its recorded members load into **Member Runs to Average**, ready to adjust. |

The browser starts beside the first group ticked under **Group Output Folder Selection**, or where the other browsers start when none is ticked. After a save it moves to the directory holding the group just saved.

## Save Group Definition

| Control | Description |
|---------|-------------|
| Save Group Definition | Writes the group's members and records that the group was defined. |
| Group Directory | Read-only. The path of the group last saved. |

Before writing, **Save Group Definition** checks the inputs. Any of these stops the save, and the page shows the reason in a red box below the button:

- the group name breaks the rules above, or there is not exactly one destination or one group to edit selected
- the group to edit is not a `<name>_group` directory or holds no `group_members.json`
- no members are selected
- a member is not an output run folder (its name has no `output_`), does not exist, or holds no `storesList.csv`

A successful save creates the group directory if needed and writes `group_members.json` and `completed_steps.json` into it. The browser in the [Group Output Folder Selection](../parameters.md#group-output-folder-selection) card then refreshes so the new group can be ticked, and the sidebar marks **Label Groups** done. See [Output data model](../outputs.md#group-analysis-group-directories) for the files a group directory holds.
