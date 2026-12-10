# Input Metadata

Collects the metadata an NWB file needs that GuPPy cannot read from the data: the session and subject, the optical hardware, the biological reagents, and which of them each channel used. The page saves it as `nwb_metadata.yaml` in the run folder, and the **Export to NWB** button in the sidebar applies it. For the task from start to finish, see [Export a session to NWB](../../how-to/export-to-nwb.md).

The page opens as a tab beside the homepage when you click **Input Metadata** in the sidebar, under **Step 6: Input Metadata**. It needs **Step 1: Label Stores** in each selected run, since the channels come from `storesList.csv`. Each session's form is named `<session> (<run>)`. With several sessions selected, the tab holds one inner tab per session; with one, the name goes in the tab's own title.

A session GuPPy read from an NWB file, local or on DANDI, gets no form. When every selected session is of that kind, no tab opens and a notification says the export can run directly. A run with **Combine Data?** set to true opens no tab and shows an error.

```{image} ../../_static/images/input_metadata.png
:alt: The top of the NWB metadata page: the page header, the strip for reusing metadata from another session, and the Core NWB Metadata card with its Session, Experimenter and Subject sections filled in, above the Optical Hardware and Biological Reagents cards
```

Fields required for export carry a red asterisk after their label. A `?` beside a label shows what the field expects. Each page starts from the run's saved `nwb_metadata.yaml` when there is one, and from an empty form otherwise.

## Reuse metadata from another session

A file picker at the top of the page. Choosing any `nwb_metadata.yaml` on disk fills the whole form and the **Raw YAML (advanced)** editor from it, and a green alert names the file. Nothing is written until you click **Save Metadata**. A file that is not valid YAML shows a red alert and leaves the form unchanged.

## Core NWB Metadata

| Section | Field | Description |
|---------|-------|-------------|
| Session | Session Description | Required. A description of the session. |
| Session | Identifier | A unique identifier for the session. Generated at export when left blank. |
| Session | Session Start Time | When the recording started, in ISO 8601, as in `2018-10-30T10:33:32-05:00`. Required for every acquisition format except TDT and NWB. |
| Session | Lab, Institution | Where the data was recorded. |
| Experimenter | (one field per experimenter) | Last name first, as in `Doe, Jane`. **Add Experimenter** adds a field and the trash button deletes one. Blank fields are left out. |
| Subject | Subject ID | Required. The lab's identifier for the subject. |
| Subject | Sex | Required. `M`, `F`, `U` (unknown) or `O` (other). |
| Subject | Species | Required. The Latin binomial, as in `Mus musculus`. |
| Subject | Genotype, Strain | The subject's genotype and strain, as in `C57BL/6J`. |
| Subject | Age, Date of Birth | A toggle picks which one the form shows and saves. Age is an ISO 8601 duration, as in `P90D`; Date of Birth is an ISO 8601 date. |

## Optical Hardware and Biological Reagents

Two cards that define each device and reagent once, by name, so channels and other entries can link to it.

**Optical Hardware** holds a section for each of: Optical Fiber Models, Optical Fibers, Excitation Source Models, Excitation Sources, Photodetector Models, Photodetectors, Band Optical Filter Models, Band Optical Filters, Dichroic Mirror Models and Dichroic Mirrors. A model is the part as the manufacturer sells it; an instance is the one in your rig, and its required **Model** dropdown links it to a model.

**Biological Reagents** holds Viruses, Virus Injections and Indicators. A virus injection links to a virus through **Viral Vector**, and an indicator links to an injection through **Viral Vector Injection**.

Each section's heading shows how many entries it holds. **Add &lt;entry&gt;**, as in **Add Optical Fiber Model**, adds an entry as a collapsed card titled by its **Name**, and **Remove** inside the card deletes it.

| Field | Description |
|-------|-------------|
| Name | Required. The entry's unique name, which every link dropdown lists it by. An entry with no name is left out of the YAML. |
| Description | Free-form text. |
| Category fields | The attributes the NWB fiber photometry extensions define for that type, with their required marks and help text. Fixed choices are dropdowns; a range is a pair of **[min]** and **[max]** numbers. |
| Fiber Insertion (optional) | On optical fibers only: where the fiber was implanted. |
| Link dropdowns | List the names of the entries defined in the target section. They update as entries are added, renamed or removed. |

A required dropdown with fixed choices starts on its first choice. A required link dropdown starts on the first entry of its target section and offers no blank once that section has an entry.

## Fiber Photometry Channels

One section per recording site, holding a card for its control channel and one for its signal channel, each headed by the role and its store name. The channels come from `storesList.csv` and cannot be added or removed here.

```{image} ../../_static/images/input_metadata_channels.png
:alt: The Fiber Photometry Channels card showing one recording site section containing a control and a signal channel card, each with excitation and emission wavelength fields and dropdowns linking the indicator, optical fiber, excitation source and photodetector
```

| Field | Description |
|-------|-------------|
| Excitation Wavelength (nm), Emission Wavelength (nm) | Required. |
| Indicator, Optical Fiber, Excitation Source, Photodetector | Required links to entries defined above. |
| Dichroic Mirror | Optional link to a dichroic mirror. |
| Excitation Filter, Emission Filter | Optional links to band optical filters. |

## Raw YAML (advanced)

A collapsed card holding the YAML that **Save Metadata** writes. It changes only when the page opens, when a file is loaded, and when you click **Build & Preview YAML**. Edits typed here are saved as typed and do not update the form, and the next **Build & Preview YAML** replaces them with the form's contents.

## Build & Preview YAML and Save Metadata

| Control | Description |
|---------|-------------|
| Build & Preview YAML | Writes the form into the **Raw YAML (advanced)** editor and checks it. |
| Save Metadata | Checks the YAML in the editor and writes it to `<run folder>/nwb_metadata.yaml`. |
| Saved to | The path of the last save. |

**Save Metadata** writes the editor's YAML, so changes made in the form are saved only after **Build & Preview YAML**.

Both buttons check that every required field above is filled, that every link names an entry that exists, and that **Session Start Time** is a valid ISO 8601 timestamp. Problems show in a red alert above the buttons, one line each; the alert hides when the check passes. **Save Metadata** writes nothing while there are problems. A save marks Step 6 done for the run in the sidebar.

See [Output data model](../outputs.md#step-6-input-metadata) for what the file holds.

## Export to NWB

**Export to NWB**, under **Step 7: Export to NWB** in the sidebar, writes one NWB file per selected run. It opens no page. A progress bar below the button advances once per session.

Before writing anything it checks the whole selection, and stops with an error if **Combine Data?** is true or if any run had its artifacts removed with `Concatenate`.

For a session read from raw acquisition files, the file holds the raw data, the events and GuPPy's outputs, with the run's `nwb_metadata.yaml` applied on top of the metadata read from the data. The export runs without a saved `nwb_metadata.yaml`, but a session whose format records no start time then fails. For a session read from an NWB file, the export writes a copy of the source with GuPPy's outputs added, on the extension versions the source used, and leaves the source unchanged.

A session that fails is skipped and the rest continue. When all succeed, a notification reads `Export to NWB complete.`; otherwise an error names each failed session, its run and the reason. Running the export again overwrites each file.

See [Output data model](../outputs.md#step-7-export-to-nwb) for the file name and layout.
