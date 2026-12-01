"""Panel widget for editing the NWB metadata of every selected session at once (channel-centric, schema-driven).

GuPPy fixes the fiber-photometry channels (rows) from the sessions' ``storesList.csv`` files; the user
annotates each channel with wavelengths and device links (dropdowns), and defines a
device library once. Fields that differ from one session to the next can each be read
from a column of the project's session table. Field labels, required markers, and help text come from the
installed ndx specs via :func:`guppy.utils.nwb_metadata.field_specs`. Structured
widgets feed a YAML ``CodeEditor`` that is the authoritative serialized artifact.

The visual design ("Clean clinical" register) lives in
:mod:`guppy.frontend.nwb_form_style`: tokens, per-widget shadow-root stylesheets,
and the inline-styled HTML chrome helpers used below.
"""

import logging

import panel as pn

from . import nwb_form_style as style
from .input_parameters import CARD_STYLES, SECTION_STYLES
from .row_controls import delete_row_button
from .typography import title_case
from ..utils.nwb_metadata import (
    CATEGORIES,
    CHANNEL_LINKS,
    CHANNEL_REQUIRED_LINKS,
    PER_SESSION_KEYS,
    Channel,
    FieldSpec,
    build_metadata_dict,
    dumps_yaml,
    field_specs,
    loads_yaml,
    parse_metadata_dict,
    session_table_column_mapping,
)

logger = logging.getLogger(__name__)

_SEX_OPTIONS = ["", "M", "F", "U", "O"]
# Scalar NWBFile/Subject fields that are genuinely required (identifier auto-generates if blank).
_REQUIRED_SCALARS = {"session_description", "subject_id", "sex", "species"}
# Help text shown as the little "?" tooltip on each session/subject field.
_SCALAR_DOCS = {
    "session_description": "A description of the experimental session.",
    "identifier": "A unique identifier for the session. Auto-generated if left blank.",
    "session_start_time": (
        "Date and time the recording started, ISO 8601, e.g. '2018-10-30T10:33:32-05:00'. "
        "Leave blank for a TDT session, whose tank header records it."
    ),
    "lab": "Name of the lab that produced this data.",
    "institution": "Institution where the experiment was performed.",
    "subject_id": "Unique identifier for the subject (lab convention).",
    "sex": "Sex of the subject: M, F, U (unknown) or O (other).",
    "species": "Latin binomial species name, e.g. 'Mus musculus'.",
    "genotype": "Genetic strain. If absent, assume wild type (WT).",
    "strain": "The strain of the subject, e.g. 'C57BL/6J'.",
}
# Device categories describing biology rather than hardware (grouped separately in the library).
_BIOLOGY_CATEGORIES = {"virus", "virus_injection", "indicator"}

# Every single-value field shares one width, so a group of them wraps into even columns.
_FIELD_WIDTH = 300


def _fields(*fields: object) -> pn.FlexBox:
    """Lay fields out in one row that wraps onto as many lines as the page width needs.

    Parameters
    ----------
    *fields : object
        Panel objects to lay out, in reading order.

    Returns
    -------
    panel.FlexBox
        The fields, stretched to the width of their container.
    """
    return pn.FlexBox(*fields, sizing_mode="stretch_width")


def _sheets(required: bool) -> list[str]:
    """Per-widget stylesheet list for an input: the required mark when required, otherwise nothing."""
    return [style.REQUIRED_STYLESHEET] if required else []


class MetadataSelector:
    """Editor for the NWB metadata overlay shared by every selected session.

    Parameters
    ----------
    channels : list of Channel
        Every channel found across the selected sessions.
    initial_metadata : dict
        Metadata to fill the form with; empty for a blank form.
    require_session_start_time : bool, optional
        Whether to mark the session start time as required. Default = False.
    session_table_columns : list of str, optional
        The session table's own columns, offered as sources for the fields that differ by session.
        Default = no columns.
    """

    def __init__(
        self,
        channels: list[Channel],
        initial_metadata: dict,
        require_session_start_time: bool = False,
        session_table_columns: list[str] | None = None,
    ) -> None:
        self.channels = channels
        self.session_table_columns = session_table_columns or []
        # Only the formats whose raw files carry no recording start time make the user supply one,
        # so the required mark is per-session rather than a property of the field.
        self.required_scalars = _REQUIRED_SCALARS | ({"session_start_time"} if require_session_start_time else set())
        self.alert = pn.pane.Alert(
            "#### No alerts !!",
            alert_type="success",
            sizing_mode="stretch_width",
            margin=(0, 0, 10, 0),
            visible=False,
        )

        devices, channel_rows, scalars = parse_metadata_dict(metadata=initial_metadata, channels=channels)
        self._remember_table_identity(scalars)

        # Tracking structures populated as widgets are built.
        self.device_entry_records: dict[str, list[dict]] = {key: [] for key in CATEGORIES}
        self.device_containers: dict[str, pn.Column] = {
            key: pn.Column(sizing_mode="stretch_width") for key in CATEGORIES
        }
        self.category_sections: dict[str, pn.WidgetBox] = {}
        self.channel_records: list[dict] = []
        # Link dropdowns whose options are device names; channel ones are fixed, device ones rebuild.
        # Each entry is (select, target_category, required); required links carry no empty option.
        self.channel_link_selects: list[tuple[pn.widgets.Select, str, bool]] = []
        self.device_link_selects: list[tuple[pn.widgets.Select, str, bool]] = []

        scalar_card = self._build_scalar_section(scalars)
        per_session_card = self._build_per_session_section(session_table_column_mapping(initial_metadata))
        library_section = self._build_device_library(devices)
        channel_card = self._build_channel_table(channel_rows)

        self.code_editor = pn.widgets.CodeEditor(
            value="", theme="tomorrow", language="yaml", height=400, sizing_mode="stretch_width"
        )
        self.load_existing = pn.widgets.FileInput(accept=".yaml,.yml", width=320)
        self.load_existing.param.watch(self._on_file_upload, "value")
        load_strip = pn.Row(
            style.intro_note("Reuse metadata from another session: load any <code>nwb_metadata.yaml</code> on disk."),
            pn.Spacer(sizing_mode="stretch_width"),
            self.load_existing,
            sizing_mode="stretch_width",
            styles={
                **SECTION_STYLES,
                "padding-top": "8px",
                "padding-left": "12px",
                "padding-right": "12px",
                "align-items": "center",
            },
            margin=(5, 10),
        )
        self.build_config = pn.widgets.Button(
            name="Build & Preview YAML",
            sizing_mode="stretch_width",
        )
        self.save = pn.widgets.Button(
            name="Save Metadata",
            button_type="primary",
            sizing_mode="stretch_width",
        )
        self.path = pn.widgets.TextInput(
            name="Saved to",
            disabled=True,
            sizing_mode="stretch_width",
        )

        advanced_card = pn.Card(
            style.help_note(
                "The structured form above is the source of truth. Edit this YAML directly only if the form "
                "can't express something, then Save."
            ),
            self.code_editor,
            title="Raw YAML (advanced)",
            collapsed=True,
            sizing_mode="stretch_width",
            styles=CARD_STYLES,
        )
        action_footer = pn.Column(
            self.alert,
            pn.Row(self.build_config, self.save, sizing_mode="stretch_width"),
            self.path,
            sizing_mode="stretch_width",
            styles={**SECTION_STYLES, "padding-top": "8px", "padding-left": "12px", "padding-right": "12px"},
            margin=(5, 10),
        )

        self.widget = pn.Column(
            pn.pane.Markdown("## NWB Metadata", sizing_mode="stretch_width"),
            style.intro_note(
                "Provide the metadata needed to export the selected sessions to NWB. Everything entered here "
                "applies to every session; read the values that differ by session, such as the subject, from "
                "your session table under <strong>Values That Differ by Session</strong>. Define each piece of "
                "hardware and biology once under <strong>Optical Hardware</strong> and <strong>Biological "
                "Reagents</strong>, link them to each channel under <strong>Fiber Photometry Channels</strong>, "
                "then <strong>Build &amp; Preview YAML</strong> and <strong>Save</strong>. The channels themselves "
                "are fixed by your <code>storesList.csv</code> files."
            ),
            load_strip,
            scalar_card,
            per_session_card,
            library_section,
            channel_card,
            advanced_card,
            action_footer,
            sizing_mode="stretch_width",
            styles={"padding": "0 0 40px 0"},
        )

        self.refresh_link_options()
        self.set_yaml(
            build_metadata_dict(
                devices=self.get_devices(),
                channel_rows=self.get_channel_rows(),
                scalars=self.get_scalars(),
                channels=channels,
                session_table_columns=self.get_session_table_columns(),
            )
        )

    # ------------------------------------------------------------------------------------------------------------------
    # Session & Subject
    # ------------------------------------------------------------------------------------------------------------------
    def _build_scalar_section(self, scalars: dict) -> pn.Card:
        def text(name: str, **keywords: object) -> pn.widgets.TextInput:
            return pn.widgets.TextInput(
                name=style.humanize(name),
                value=scalars.get(name, ""),
                description=_SCALAR_DOCS.get(name),
                width=_FIELD_WIDTH,
                stylesheets=_sheets(name in self.required_scalars),
                **keywords,
            )

        self.session_description = pn.widgets.TextAreaInput(
            name="Session Description",
            value=scalars.get("session_description", ""),
            description=_SCALAR_DOCS["session_description"],
            sizing_mode="stretch_width",
            resizable=False,
            stylesheets=[*_sheets(True), style.GROWING_TEXT_AREA_STYLESHEET],
        )
        self.identifier = text("identifier", placeholder="leave blank to auto-generate")
        self.session_start_time = text("session_start_time", placeholder="e.g. 2018-10-30T10:33:32-05:00")
        self.lab = text("lab")
        self.institution = text("institution")

        # Experimenter repeater.
        self.experimenter_box = _fields()
        self.experimenter_inputs: list[pn.widgets.TextInput] = []
        add_experimenter = pn.widgets.Button(name="Add Experimenter", width=180)
        add_experimenter.on_click(lambda event: self._add_experimenter(""))
        for name in scalars.get("experimenter") or [""]:
            self._add_experimenter(name)

        self.subject_id = text("subject_id")
        self.sex = pn.widgets.Select(
            name="Sex",
            value=scalars.get("sex", "") or "",
            options=_SEX_OPTIONS,
            description=_SCALAR_DOCS["sex"],
            width=130,
            stylesheets=_sheets(True),
        )
        self.species = text("species", placeholder="e.g. Mus musculus")
        self.genotype = text("genotype")
        self.strain = text("strain")

        # Age XOR date of birth.
        self.age = pn.widgets.TextInput(
            name="Age (ISO 8601, e.g. P90D)",
            value=scalars.get("age", ""),
            width=270,
            stylesheets=_sheets(False),
        )
        self.date_of_birth = pn.widgets.TextInput(
            name="Date of Birth (ISO 8601)",
            value=scalars.get("date_of_birth", ""),
            width=270,
            stylesheets=_sheets(False),
        )
        self.age_or_dob = pn.widgets.RadioBoxGroup(
            name="Specify Subject By",
            options={"Age": "Age", "Date of Birth": "Date of birth"},
            value="Date of birth" if scalars.get("date_of_birth") else "Age",
            inline=True,
        )
        self.age_or_dob.param.watch(lambda event: self._sync_age_dob(), "value")
        self._sync_age_dob()

        return pn.Card(
            style.section_box(
                "Session",
                self.session_description,
                _fields(self.identifier, self.session_start_time, self.lab, self.institution),
            ),
            style.section_box(
                "Experimenter", self.experimenter_box, add_experimenter, note="Last name first, e.g. Doe, Jane."
            ),
            style.section_box(
                "Subject",
                _fields(self.subject_id, self.sex, self.species, self.genotype, self.strain),
                self.age_or_dob,
                pn.Row(self.age, self.date_of_birth),
            ),
            title="Core NWB Metadata",
            collapsed=False,
            sizing_mode="stretch_width",
            styles=CARD_STYLES,
        )

    def _add_experimenter(self, value: str) -> None:
        row = pn.Row()
        text_input = pn.widgets.TextInput(
            value=value,
            placeholder="Last, First",
            width=_FIELD_WIDTH,
        )
        remove = delete_row_button(description="Delete this experimenter")
        remove.on_click(lambda event: self._remove_experimenter(row, text_input))
        row[:] = [text_input, remove]
        self.experimenter_inputs.append(text_input)
        self.experimenter_box.append(row)

    def _remove_experimenter(self, row: pn.Row, text_input: pn.widgets.TextInput) -> None:
        if text_input in self.experimenter_inputs:
            self.experimenter_inputs.remove(text_input)
        if row in self.experimenter_box:
            self.experimenter_box.remove(row)

    def _sync_age_dob(self) -> None:
        by_age = self.age_or_dob.value == "Age"
        self.age.visible = by_age
        self.date_of_birth.visible = not by_age

    # ------------------------------------------------------------------------------------------------------------------
    # Values that differ by session
    # ------------------------------------------------------------------------------------------------------------------
    def _build_per_session_section(self, mapping: dict[str, dict[str, str]]) -> pn.Card:
        # One dropdown per field that can differ by session, offering the session table's columns.
        # A column a saved mapping names stays selectable even once the table drops it, so the
        # mapping is shown as saved and Build reports the missing column.
        self.per_session_selects: dict[tuple[str, str], pn.widgets.Select] = {}
        boxes = []
        for section, keys in PER_SESSION_KEYS.items():
            selects = []
            for key in keys:
                saved_column = mapping.get(section, {}).get(key, "")
                select = pn.widgets.Select(
                    name=style.humanize(key),
                    options=list(dict.fromkeys(["", *self.session_table_columns, saved_column])),
                    value=saved_column,
                    width=_FIELD_WIDTH,
                )
                select.param.watch(lambda event: self._show_column_hints(), "value")
                self.per_session_selects[(section, key)] = select
                selects.append(select)
            boxes.append(style.section_box("Session" if section == "NWBFile" else section, _fields(*selects)))
        if self.session_table_columns:
            note = (
                "Pick the session-table column each field is read from. A session whose cell is filled uses "
                "that value; one whose cell is empty, or a field with no column picked, uses the value entered "
                "under <strong>Core NWB Metadata</strong>."
            )
        else:
            note = (
                "This project has no session table columns yet. Add columns such as the subject and its sex "
                "to the session table to give each session its own values; until then every session uses the "
                "values entered under <strong>Core NWB Metadata</strong>."
            )
        # Each text field's own placeholder, restored when its field stops being read from the table.
        self.default_placeholders = {
            key: getattr(self, key).placeholder
            for keys in PER_SESSION_KEYS.values()
            for key in keys
            if isinstance(getattr(self, key), (pn.widgets.TextInput, pn.widgets.TextAreaInput))
        }
        self._show_column_hints()
        return pn.Card(
            style.help_note(note),
            *boxes,
            title="Values That Differ by Session",
            collapsed=False,
            sizing_mode="stretch_width",
            styles=CARD_STYLES,
        )

    def _show_column_hints(self) -> None:
        # A field read from the table says so in its placeholder, since its shared value is only
        # the fallback for sessions whose cell is empty.
        for (_section, key), select in self.per_session_selects.items():
            if key in self.default_placeholders:
                getattr(self, key).placeholder = (
                    f"from session-table column '{select.value}'" if select.value else self.default_placeholders[key]
                )

    def get_session_table_columns(self) -> dict[str, dict[str, str]]:
        """Return the session-table column picked for each per-session field, leaving out fields with none."""
        mapping: dict[str, dict[str, str]] = {}
        for (section, key), select in self.per_session_selects.items():
            if select.value:
                mapping.setdefault(section, {})[key] = select.value
        return mapping

    def _set_session_table_columns(self, mapping: dict[str, dict[str, str]]) -> None:
        for (section, key), select in self.per_session_selects.items():
            column = mapping.get(section, {}).get(key, "")
            select.options = list(dict.fromkeys(["", *self.session_table_columns, column]))
            select.value = column

    # ------------------------------------------------------------------------------------------------------------------
    # Device library
    # ------------------------------------------------------------------------------------------------------------------
    def _build_device_library(self, devices: dict[str, list[dict]]) -> pn.Column:
        hardware = [key for key in CATEGORIES if key not in _BIOLOGY_CATEGORIES]
        biology = [key for key in CATEGORIES if key in _BIOLOGY_CATEGORIES]
        groups = []
        for group_name, keys in (("Optical Hardware", hardware), ("Biological Reagents", biology)):
            category_sections = [self._build_category_section(key, devices.get(key, [])) for key in keys]
            groups.append(
                pn.Card(
                    *category_sections,
                    title=group_name,
                    collapsed=False,
                    sizing_mode="stretch_width",
                    styles=CARD_STYLES,
                )
            )
        return pn.Column(*groups, sizing_mode="stretch_width")

    def _build_category_section(self, key: str, entries: list[dict]) -> pn.WidgetBox:
        category = CATEGORIES[key]
        add_button = pn.widgets.Button(
            name=f"Add {title_case(category.singular)}",
            width=240,
        )
        add_button.on_click(lambda event, k=key: (self._add_device(k, {}), self.refresh_link_options()))
        section = style.section_box(title_case(category.label), self.device_containers[key], add_button)
        self.category_sections[key] = section
        for entry in entries:
            self._add_device(key, entry)
        self._retitle_category(key)
        return section

    def _retitle_category(self, key: str) -> None:
        """Show the live instance count in a category's heading so the library is scannable."""
        section = self.category_sections.get(key)
        if section is None:
            return
        count = len(self.device_entry_records[key])
        label = title_case(CATEGORIES[key].label)
        section[0].object = f"### {label}  ·  {count}" if count else f"### {label}"

    def _add_device(self, category_key: str, entry: dict) -> None:
        fields: list[tuple[FieldSpec, object]] = []  # (spec, widget or list-row)
        rows = [_fields()]
        name_widget = None
        for spec in field_specs(category_key):
            if spec.target == "insertion" and len(rows) == 1:
                rows.extend([style.subgroup_label("Fiber Insertion (optional)"), _fields()])
            widget = self._make_field_widget(spec, entry)
            fields.append((spec, widget))
            rows[-1].append(widget)
            if spec.name == "name":
                name_widget = widget

        remove = pn.widgets.Button(name="Remove", width=110)
        # Each instance is its own collapsible card, titled by its name so a category with many is navigable.
        title = name_widget.value or "(unnamed)"
        header = style.item_title(title)
        card = pn.Card(
            pn.Column(*rows, remove, sizing_mode="stretch_width", styles=style.BOTTOM_BUFFER_STYLES),
            title=title,
            header=header,
            header_background=style.ITEM_HEADER_BACKGROUND,
            active_header_background=style.ITEM_HEADER_BACKGROUND,
            collapsed=True,
            sizing_mode="stretch_width",
            styles=style.COLLAPSIBLE_CARD_STYLES,
            stylesheets=[style.FLAT_CARD_STYLESHEET],
        )
        if name_widget is not None:

            def _on_name_change(event: object, card: pn.Card = card, header: pn.pane.HTML = header) -> None:
                # Retitle the card and propagate the new name into every link dropdown that points here.
                card.title = header.object = event.new or "(unnamed)"
                self.refresh_link_options()

            name_widget.param.watch(_on_name_change, "value")
        record = {"container": card, "fields": fields}
        remove.on_click(lambda event: self._remove_device(category_key, record))
        self.device_entry_records[category_key].append(record)
        self.device_containers[category_key].append(card)
        self._retitle_category(category_key)

    def _remove_device(self, category_key: str, record: dict) -> None:
        if record in self.device_entry_records[category_key]:
            self.device_entry_records[category_key].remove(record)
        if record["container"] in self.device_containers[category_key]:
            self.device_containers[category_key].remove(record["container"])
        self._retitle_category(category_key)
        # Drop the removed device from every link dropdown that pointed at it.
        self.refresh_link_options()

    def _make_field_widget(self, spec: FieldSpec, entry: dict) -> pn.viewable.Viewable:
        label = style.humanize(spec.name)
        value = entry.get(spec.name)
        if spec.link_target:
            select = pn.widgets.Select(
                name=label,
                options=[""],
                value=(value or ""),
                description=spec.doc,
                width=_FIELD_WIDTH,
                stylesheets=_sheets(spec.required),
            )
            self.device_link_selects.append((select, spec.link_target, spec.required))
            return select
        if spec.options:
            # Enumerated value -> dropdown. Required enums carry no empty option (default to the first
            # choice); optional ones keep a blank. Any unknown current value is preserved as a choice.
            options = list(spec.options)
            current = "" if value is None else str(value)
            if spec.required:
                choices = options if current in options else [*options, current] if current else options
                chosen = current if current in options else (current or options[0])
            else:
                choices = ["", *options] if current in ("", *options) else ["", *options, current]
                chosen = current
            return pn.widgets.Select(
                name=label,
                options={title_case(choice): choice for choice in choices},
                value=chosen,
                description=spec.doc,
                width=_FIELD_WIDTH,
                stylesheets=_sheets(spec.required),
            )
        if spec.is_list:
            # Spec shape [2] is a numeric (min, max) pair: enforce float entry with FloatInput.
            low = pn.widgets.FloatInput(
                name=f"{label} [min]",
                value=_as_float(value, 0),
                width=160,
                stylesheets=_sheets(spec.required),
            )
            high = pn.widgets.FloatInput(
                name=f"{label} [max]",
                value=_as_float(value, 1),
                width=160,
                stylesheets=_sheets(spec.required),
            )
            row = pn.Row(low, high)
            row._field_pair = (low, high)  # noqa: SLF001
            return row
        if spec.dtype == "float":
            # Numeric attribute (e.g. numerical_aperture): a FloatInput rejects non-numeric text up front.
            return pn.widgets.FloatInput(
                name=label,
                value=_as_float(value),
                description=spec.doc,
                width=_FIELD_WIDTH,
                stylesheets=_sheets(spec.required),
            )
        return pn.widgets.TextInput(
            name=label,
            value=("" if value is None else str(value)),
            description=spec.doc,
            width=_FIELD_WIDTH,
            stylesheets=_sheets(spec.required),
        )

    # ------------------------------------------------------------------------------------------------------------------
    # Channel table (fixed rows)
    # ------------------------------------------------------------------------------------------------------------------
    def _build_channel_table(self, channel_rows: list[dict]) -> pn.Card:
        # Three-tier hierarchy mirroring the device library: the white section holds one tinted
        # group per recording site, each holding the white channel instances (one per role). Channel
        # records/link-selects are appended in canonical channel order so the read-back stays aligned.
        recording_site_to_cards: dict[str, list[pn.Card]] = {}
        for index, channel in enumerate(self.channels):
            saved = channel_rows[index] if index < len(channel_rows) else {}
            fields: dict[str, object] = {}
            excitation = pn.widgets.FloatInput(
                name="Excitation Wavelength (nm)",
                value=_as_float(saved.get("excitation_wavelength_in_nm")),
                width=184,
                stylesheets=_sheets(True),
            )
            emission = pn.widgets.FloatInput(
                name="Emission Wavelength (nm)",
                value=_as_float(saved.get("emission_wavelength_in_nm")),
                width=184,
                stylesheets=_sheets(True),
            )
            fields["excitation_wavelength_in_nm"] = excitation
            fields["emission_wavelength_in_nm"] = emission
            link_widgets = []
            for link_name, target in CHANNEL_LINKS.items():
                required = link_name in CHANNEL_REQUIRED_LINKS
                select = pn.widgets.Select(
                    name=style.humanize(link_name),
                    options=[""],
                    value=(saved.get(link_name) or ""),
                    width=176,
                    stylesheets=_sheets(required),
                )
                self.channel_link_selects.append((select, target, required))
                fields[link_name] = select
                link_widgets.append(select)
            self.channel_records.append({"fields": fields})
            instance_card = pn.Card(
                style.channel_role_chip(channel.role, channel.store_name),
                _fields(excitation, emission, *link_widgets),
                hide_header=True,
                sizing_mode="stretch_width",
                styles=style.ITEM_CARD_STYLES,
                stylesheets=[style.FLAT_CARD_STYLESHEET],
            )
            recording_site_to_cards.setdefault(channel.recording_site, []).append(instance_card)

        recording_site_sections = [
            style.section_box(recording_site.upper(), *instance_cards)
            for recording_site, instance_cards in recording_site_to_cards.items()
        ]
        return pn.Card(
            *recording_site_sections,
            title="Fiber Photometry Channels",
            collapsed=False,
            sizing_mode="stretch_width",
            styles=CARD_STYLES,
        )

    # ------------------------------------------------------------------------------------------------------------------
    # Read form state
    # ------------------------------------------------------------------------------------------------------------------
    def refresh_link_options(self) -> None:
        """Repopulate every link dropdown from the currently-defined device names.

        Required links carry no empty option (defaulting to the first available
        device) so a channel/instance can never be silently left unlinked; if no
        device of that category exists yet, the only option is empty and the
        Build/Save validation reports it as missing.
        """
        names_by_category = {
            key: [name for name in (self._entry_name(record) for record in records) if name]
            for key, records in self.device_entry_records.items()
        }
        for select, target_category, required in (*self.channel_link_selects, *self.device_link_selects):
            names = names_by_category.get(target_category, [])
            options = list(names) if (required and names) else ["", *names]
            current = select.value
            select.options = options
            select.value = current if current in options else options[0]

    @staticmethod
    def _entry_name(record: dict) -> str:
        for spec, widget in record["fields"]:
            if spec.name == "name":
                return (widget.value or "").strip()
        return ""

    def get_devices(self) -> dict[str, list[dict]]:
        """Return the current device library as {category: [entry dict]} (named entries only)."""
        devices: dict[str, list[dict]] = {}
        for key, records in self.device_entry_records.items():
            entries = []
            for record in records:
                entry = {}
                for spec, widget in record["fields"]:
                    value = _read_widget(spec, widget)
                    if value is not None:
                        entry[spec.name] = value
                if entry.get("name"):
                    entries.append(entry)
            devices[key] = entries
        return devices

    def get_channel_rows(self) -> list[dict]:
        """Return the per-channel annotations (wavelengths + device links), aligned to the channels."""
        rows = []
        for record in self.channel_records:
            row = {}
            for name, widget in record["fields"].items():
                value = widget.value
                if name in CHANNEL_LINKS:
                    if value:
                        row[name] = value
                elif value is not None:  # FloatInput wavelength
                    row[name] = float(value)
            rows.append(row)
        return rows

    def get_scalars(self) -> dict:
        """Return the NWBFile/Subject scalar values (experimenter list; age xor date_of_birth)."""
        experimenter = [text_input.value.strip() for text_input in self.experimenter_inputs if text_input.value.strip()]
        scalars = {
            "session_description": self.session_description.value,
            "identifier": self.identifier.value,
            "session_start_time": self.session_start_time.value,
            "lab": self.lab.value,
            "institution": self.institution.value,
            "experimenter": experimenter,
            "subject_id": self.subject_id.value,
            "sex": self.sex.value,
            "species": self.species.value,
            "genotype": self.genotype.value,
            "strain": self.strain.value,
            # Carried through rather than re-emitted blank: the form offers no widget for either,
            # so defaulting them here would overwrite a name set by hand in the YAML.
            "fiber_photometry_table_name": self.fiber_photometry_table_name,
            "fiber_photometry_table_description": self.fiber_photometry_table_description,
        }
        if self.age_or_dob.value == "Age":
            scalars["age"] = self.age.value
            scalars["date_of_birth"] = ""
        else:
            scalars["age"] = ""
            scalars["date_of_birth"] = self.date_of_birth.value
        return scalars

    def _remember_table_identity(self, scalars: dict) -> None:
        """Hold on to the FiberPhotometryTable name/description, which the form does not edit."""
        self.fiber_photometry_table_name = scalars.get("fiber_photometry_table_name", "")
        self.fiber_photometry_table_description = scalars.get("fiber_photometry_table_description", "")

    def set_from_metadata(self, metadata: dict) -> None:
        """Rebuild the whole form from a saved metadata dict."""
        devices, channel_rows, scalars = parse_metadata_dict(metadata=metadata, channels=self.channels)
        self._remember_table_identity(scalars)
        self._set_session_table_columns(session_table_column_mapping(metadata))
        # Scalars.
        self.session_description.value = scalars.get("session_description", "")
        self.identifier.value = scalars.get("identifier", "")
        self.session_start_time.value = scalars.get("session_start_time", "")
        self.lab.value = scalars.get("lab", "")
        self.institution.value = scalars.get("institution", "")
        self.subject_id.value = scalars.get("subject_id", "")
        self.sex.value = scalars.get("sex", "") or ""
        self.species.value = scalars.get("species", "")
        self.genotype.value = scalars.get("genotype", "")
        self.strain.value = scalars.get("strain", "")
        self.age.value = scalars.get("age", "")
        self.date_of_birth.value = scalars.get("date_of_birth", "")
        self.age_or_dob.value = "Date of birth" if scalars.get("date_of_birth") else "Age"
        self.experimenter_box[:] = []
        self.experimenter_inputs = []
        for name in scalars.get("experimenter") or [""]:
            self._add_experimenter(name)
        # Devices: clear and rebuild (device link-selects are recreated by _add_device).
        self.device_link_selects = []
        for key in CATEGORIES:
            self.device_entry_records[key] = []
            self.device_containers[key][:] = []
            for entry in devices.get(key, []):
                self._add_device(key, entry)
            self._retitle_category(key)
        # Channel wavelengths (non-link) can be set directly; refresh the link dropdowns so the
        # just-added device names become valid options before assigning the saved link selections.
        for index, record in enumerate(self.channel_records):
            saved = channel_rows[index] if index < len(channel_rows) else {}
            for name, widget in record["fields"].items():
                if name not in CHANNEL_LINKS:
                    widget.value = _as_float(saved.get(name))
        self.refresh_link_options()
        for index, record in enumerate(self.channel_records):
            saved = channel_rows[index] if index < len(channel_rows) else {}
            for name, widget in record["fields"].items():
                if name in CHANNEL_LINKS and (saved.get(name) or "") in widget.options:
                    widget.value = saved.get(name) or ""

    # ------------------------------------------------------------------------------------------------------------------
    # YAML editor + callbacks
    # ------------------------------------------------------------------------------------------------------------------
    def get_yaml(self) -> dict:
        """Parse and return the metadata dict from the YAML code editor."""
        return loads_yaml(self.code_editor.value)

    def set_yaml(self, metadata: dict) -> None:
        """Serialize ``metadata`` into the YAML code editor."""
        self.code_editor.value = dumps_yaml(metadata)

    def set_alert_message(self, message: str, *, is_error: bool) -> None:
        """Set the alert text, colored red when it reports a problem and green otherwise."""
        self.alert.object = message
        self.alert.alert_type = "danger" if is_error else "success"
        self.alert.visible = message != "#### No alerts !!"

    def set_path(self, value: str) -> None:
        """Set the displayed save path."""
        self.path.value = value

    def _on_file_upload(self, event: object) -> None:
        """Load an arbitrary metadata YAML the user picked from disk into the form."""
        if not self.load_existing.value:
            return
        try:
            metadata = loads_yaml(self.load_existing.value.decode("utf-8"))
        except Exception as exception:
            self.set_alert_message(f"####Alert !! \n Could not read uploaded YAML: {exception}", is_error=True)
            return
        self.set_from_metadata(metadata)
        self.set_yaml(metadata)
        self.set_alert_message(f"#### Loaded metadata from {self.load_existing.filename}", is_error=False)

    def attach_callbacks(self, button_name_to_onclick_fn: dict[str, object]) -> None:
        """Register click-handler callbacks on this selector's buttons."""
        for button_name, onclick_fn in button_name_to_onclick_fn.items():
            getattr(self, button_name).on_click(onclick_fn)


def _as_float(value: object, index: int | None = None) -> float | None:
    """Coerce a stored value (or one element of a 2-list) to a float for a FloatInput (None if blank)."""
    if index is not None:
        if isinstance(value, (list, tuple)) and index < len(value):
            value = value[index]
        else:
            return None
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return float(value)


def _read_widget(spec: FieldSpec, widget: object) -> object:
    """Read a device field widget back into a Python value (or None to omit)."""
    if spec.link_target:
        return widget.value or None
    if spec.is_list:
        low, high = widget._field_pair  # noqa: SLF001
        if low.value is not None and high.value is not None:
            return [float(low.value), float(high.value)]
        return None
    raw = widget.value
    if spec.dtype == "float":
        # Coerced because a FloatInput yields an int for a whole number (2, not 2.0), which the
        # ndx constructors reject outright.
        return raw if raw is None else float(raw)
    if not str(raw).strip():
        return None
    return raw
