# Import Custom Events

Saves event timestamps you derived outside the acquisition system as event CSVs in a session folder, where **Step 1: Label Stores** offers each one as a store. For the task from start to finish, see [Import custom events](../../how-to/import-custom-events.md).

The page opens as a tab beside the homepage when you click **Import Custom Events** in the sidebar, above **Step 1: Label Stores**. It has one in-page tab per selected session, named after the session folder, and each tab saves into its own session.

```{image} ../../_static/images/import_custom_events.png
:alt: The Import Custom Events page with event rows under Event Name and Timestamps (s) headings, each with a name field, a paste box of one-per-row timestamps and a delete button, above the Add Event button, the overwrite checkbox and Save
```

## Event rows

Each event is a row under the **Event Name** and **Timestamps (s)** headings, with a trash button that deletes the row. The page opens with one empty row.

| Control | Description |
|---------|-------------|
| Event Name | The event's name. It becomes the file name, `<name>.csv`, and the store name on the Label Stores page. Spaces around the name are dropped. |
| Timestamps (s) | The event's times in seconds, on the recording's clock. Values may be separated by new lines, commas or spaces, so a column pasted from a spreadsheet works as is. Every value must be a number; a header or other text is an error. |
| Add Event | Adds an empty row. |

## Overwrite and Save

| Control | Description | Default |
|---------|-------------|---------|
| Overwrite existing events with the same name | Lets **Save** replace an event CSV already in the session folder. When cleared, a name that already has a file stops the save with an error. | cleared |
| Save | Writes one `<name>.csv` per row into the session folder, with a single `timestamps` column. | |

**Save** works through the rows in order and skips a row whose name and timestamps are both empty. It stops at the first row with a problem and reports it in the alert below the button. Rows above that one have already been written. The problems that stop a save are:

- a row with timestamps but no name
- a row with a name but no timestamps
- a value that is not a number, named in the message
- a name whose file already exists, when the overwrite box is cleared

When every row is saved, the alert lists the files written. Timestamps are saved in the order entered; a row whose values are not in increasing order is saved and named in a warning. With every row empty, the alert reads "No events to save" and nothing is written.

The page does not list events saved earlier. Reopening it shows one empty row.

See [Output data model](../outputs.md#files-written-outside-the-run-folder) for the file this page writes.
