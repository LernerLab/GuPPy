"""Panel widget for editing the NWB metadata of every selected session at once (channel-centric, schema-driven).

GuPPy fixes the fiber-photometry channels (rows) from the sessions' ``storesList.csv`` files; the user
annotates each channel with wavelengths and device links (dropdowns), and defines a
device library once. With several sessions, the form edits either the values every session shares
or the values of one session alone, and each single-value field can be read from a column of the
project's session table. Field labels, required markers, and help text come from the
installed ndx specs via :func:`guppy.utils.nwb_metadata.field_specs`. A read-only YAML
``CodeEditor`` previews the NeuroConv-ready file saved for the picked session.

The visual design ("Clean clinical" register) lives in
:mod:`guppy.frontend.nwb_form_style`: tokens, per-widget shadow-root stylesheets,
and the inline-styled HTML chrome helpers used below.
"""

import copy
import logging

import panel as pn
from panel.io import hold

from . import nwb_form_style as style
from .input_parameters import CARD_STYLES, SECTION_STYLES
from .plot_card import CONTROL_MARGIN, range_separator, run_folder_width, toolbar_field
from .row_controls import delete_row_button
from .typography import title_case
from ..utils.nwb_metadata import (
    CATEGORIES,
    CHANNEL_LINKS,
    CHANNEL_REQUIRED_LINKS,
    COLUMN_KEYS,
    SESSION_OVERRIDES_KEY,
    SESSION_TABLE_COLUMNS_KEY,
    Channel,
    FieldSpec,
    apply_session_values,
    build_metadata_dict,
    dumps_yaml,
    field_specs,
    hardware_sections,
    loads_yaml,
    parse_metadata_dict,
    session_file,
    session_overrides,
    session_overrides_from,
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
# A (min, max) pair: two boxes and the dash between them, together as wide as one field.
_RANGE_BOX_WIDTH = (_FIELD_WIDTH - 12) // 2

# The session picker's value for the values every session shares.
ALL_SESSIONS = "__all_sessions__"
# Marks a session in the picker that has values of its own.
_OWN_VALUES_MARK = "  (own values)"
# Marks the column a field is read from in its link menu.
_LINKED_MARK = "\u2713 "
# The link menu's item for a field entered once for every session.
_NO_COLUMN = "__no_column__"
_COLUMN_SECTION = {key: section for section, keys in COLUMN_KEYS.items() for key in keys}
# The link menu opens as wide as its items, not as narrow as its icon button, and leftward from the
# button's right edge, so a button at the right of the page keeps its menu on screen.
_LINK_MENU_STYLESHEET = (
    ".bk-Menu { width: max-content !important; white-space: nowrap; left: auto !important; right: 0 !important; }"
)
# About how many characters a locked field shows before its text is cut off: a single field, and a
# field as wide as the page.
_FIELD_CHARACTERS = 34
_WIDE_FIELD_CHARACTERS = 110


def _hover_tip(text: str) -> str:
    """Return a stylesheet showing ``text`` in a small dark box above a widget while it is hovered.

    For widgets such as the dropdown button, which have no tooltip of their own.
    """
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f"""
:host {{ position: relative; }}
:host::after {{
  content: "{escaped}";
  position: absolute;
  bottom: calc(100% + 6px);
  right: 0;
  width: max-content;
  max-width: 260px;
  padding: 4px 8px;
  border-radius: 4px;
  background: #212529;
  color: white;
  font-size: 12px;
  line-height: 1.4;
  white-space: normal;
  pointer-events: none;
  z-index: 20;
  visibility: hidden;
}}
:host(:hover)::after {{ visibility: visible; transition: visibility 0s 0.5s; }}
"""


# A field holding one session's own value, set apart from the shared values around it.
_OVERRIDDEN_STYLESHEET = f"""
:host input, :host select, :host textarea {{
  border-color: {style.OVERRIDE_ACCENT} !important;
  box-shadow: inset 3px 0 0 {style.OVERRIDE_ACCENT};
}}
"""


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
        The session table's own columns, offered as sources for the single-value fields.
        Default = no columns.
    session_channels : dict of str to list of Channel, optional
        Each session's channels, by its path below the input root. With more than one session, the
        form offers each for editing on its own. Default = no sessions to pick from.
    session_rows : dict of str to dict of str to str, optional
        Each session's row of the session table, by its path below the input root. Default = no rows.
    """

    def __init__(
        self,
        channels: list[Channel],
        initial_metadata: dict,
        require_session_start_time: bool = False,
        session_table_columns: list[str] | None = None,
        session_channels: dict[str, list[Channel]] | None = None,
        session_rows: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.channels = channels
        self.session_table_columns = session_table_columns or []
        self.session_channels = session_channels or {}
        self.session_rows = session_rows or {}
        self.metadata = copy.deepcopy(initial_metadata)
        self.column_links = {
            key: column
            for mapping in session_table_column_mapping(initial_metadata).values()
            for key, column in mapping.items()
        }
        self.view = ALL_SESSIONS
        # Set while the form is filled from the metadata, so the fill is not taken for the user's edits.
        self._loading = False
        self._base_scalars: dict = {}
        self._base_hardware: dict = {}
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

        devices, channel_rows, scalars = parse_metadata_dict(metadata=self._shared_metadata(), channels=channels)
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

        picker_section = self._build_session_picker()
        scalar_card = self._build_scalar_section(scalars)
        library_section = self._build_device_library(devices)
        channel_card = self._build_channel_table(channel_rows)

        self.code_editor = pn.widgets.CodeEditor(
            value="", theme="tomorrow", language="yaml", height=400, sizing_mode="stretch_width", readonly=True
        )
        self.preview_note = style.help_note("")
        self.load_existing = pn.widgets.FileInput(accept=".yaml,.yml", width=320)
        self.load_existing.param.watch(self._on_file_upload, "value")
        load_strip = pn.Row(
            style.intro_note(
                "Start from metadata saved elsewhere: load any <code>nwb_metadata.yaml</code> on disk to fill in the "
                "values for all sessions."
            ),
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
            self.preview_note,
            self.code_editor,
            title="Saved YAML",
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
                "Provide the metadata needed to export the selected sessions to NWB. With more than one "
                "session selected, pick <strong>All sessions</strong> to enter what they share, or one session "
                "to change a value for it alone. Define each piece of "
                "hardware and biology once under <strong>Optical Hardware</strong> and <strong>Biological "
                "Reagents</strong>, link them to each channel under <strong>Fiber Photometry Channels</strong>, "
                "then <strong>Build &amp; Preview YAML</strong> and <strong>Save</strong>. The channels themselves "
                "are fixed by your <code>storesList.csv</code> files."
            ),
            load_strip,
            picker_section,
            scalar_card,
            self.hardware_notice,
            library_section,
            channel_card,
            advanced_card,
            action_footer,
            sizing_mode="stretch_width",
            styles={"padding": "0 0 40px 0"},
        )

        self._show_view()
        self.show_preview()

    # ------------------------------------------------------------------------------------------------------------------
    # Session picker
    # ------------------------------------------------------------------------------------------------------------------
    def _build_session_picker(self) -> pn.FlexBox:
        options = self._picker_options()
        self.session_picker = pn.widgets.Select(
            options=options,
            value=ALL_SESSIONS,
            # Wide enough for the longest label, own-values mark included.
            width=run_folder_width(labels=[f"{label}{_OWN_VALUES_MARK}" for label in options]),
            margin=CONTROL_MARGIN,
        )
        self.session_picker.param.watch(self._on_pick_session, "value")
        self.hardware_reset = pn.widgets.Button(
            name="Use the Shared Devices and Channels", icon="arrow-back-up", button_type="default"
        )
        self.hardware_reset.on_click(lambda event: self._reset_hardware())
        self.hardware_notice = pn.Row(
            style.help_note(
                "This session has its own devices and channels, so changes made for all sessions no longer "
                "reach them."
            ),
            self.hardware_reset,
            sizing_mode="stretch_width",
            styles={**SECTION_STYLES, "padding": "8px 12px", "align-items": "center"},
            margin=(5, 10),
            visible=False,
        )
        # The page's toolbar, as on the other per-session pages.
        return pn.FlexBox(
            toolbar_field("Session", self.session_picker),
            sizing_mode="stretch_width",
            styles={"border-bottom": f"1px solid {style.RULE_COLOR}", "padding": "8px 0 12px 0"},
            margin=(4, 10, 8, 10),
            visible=len(self.session_channels) > 1,
        )

    def _picker_options(self) -> dict[str, str]:
        own_values = session_overrides(self.metadata)
        options = {"All sessions": ALL_SESSIONS}
        for key in self.session_channels:
            options[f"{key}{_OWN_VALUES_MARK}" if key in own_values else key] = key
        return options

    def _on_pick_session(self, event: object) -> None:
        if self._loading:
            return
        self._commit_view()
        self.view = event.new
        self._show_view()

    # ------------------------------------------------------------------------------------------------------------------
    # The metadata behind the form
    # ------------------------------------------------------------------------------------------------------------------
    def _shared_metadata(self) -> dict:
        return {
            key: value
            for key, value in self.metadata.items()
            if key not in (SESSION_TABLE_COLUMNS_KEY, SESSION_OVERRIDES_KEY)
        }

    def _column_mapping(self) -> dict[str, dict[str, str]]:
        mapping: dict[str, dict[str, str]] = {}
        for key, column in self.column_links.items():
            mapping.setdefault(_COLUMN_SECTION[key], {})[key] = column
        return mapping

    def _assemble(self, *, shared: dict, overrides: dict) -> dict:
        metadata = dict(shared)
        if self.column_links:
            metadata[SESSION_TABLE_COLUMNS_KEY] = self._column_mapping()
        if overrides:
            metadata[SESSION_OVERRIDES_KEY] = overrides
        return metadata

    def _session_values(self, session: str) -> dict[str, str]:
        # A column missing from the session's row reads as empty here; Build and Save report it.
        row = self.session_rows.get(session, {})
        return {column: row.get(column, "") for column in self.column_links.values()}

    def _round_trip(self, metadata: dict) -> dict:
        # Read through the form's own parser and builder, so it compares equal to what the form builds.
        devices, channel_rows, scalars = parse_metadata_dict(metadata=metadata, channels=self.channels)
        return build_metadata_dict(devices=devices, channel_rows=channel_rows, scalars=scalars, channels=self.channels)

    def _inherited_metadata(self, session: str) -> dict:
        """Return what one session inherits: the shared values and its session-table cells."""
        return self._round_trip(
            apply_session_values(
                metadata=self._assemble(shared=self._shared_metadata(), overrides={}),
                session=session,
                session_values=self._session_values(session),
            )
        )

    def _form_metadata(self) -> dict:
        return build_metadata_dict(
            devices=self.get_devices(),
            channel_rows=self.get_channel_rows(),
            scalars=self.get_scalars(),
            channels=self.channels,
        )

    def _commit_view(self) -> None:
        """Store the form's values as the shared values, or as the viewed session's own values."""
        edited = self._form_metadata()
        overrides = dict(session_overrides(self.metadata))
        if self.view == ALL_SESSIONS:
            # A field read from a column has no shared value: each session takes its own cell.
            shared = edited
            for key in self.column_links:
                section = shared.get(_COLUMN_SECTION[key], {})
                section.pop(key, None)
                if not section:
                    shared.pop(_COLUMN_SECTION[key], None)
        else:
            shared = self._shared_metadata()
            own = session_overrides_from(edited=edited, base=self._inherited_metadata(self.view))
            if own:
                overrides[self.view] = own
            else:
                overrides.pop(self.view, None)
        self.metadata = self._assemble(shared=shared, overrides=overrides)

    def get_metadata(self) -> dict:
        """Return the metadata the form holds: the shared values, the column links, and each session's own values."""
        self._commit_view()
        return copy.deepcopy(self.metadata)

    def _show_view(self) -> None:
        """Fill the form with the shared values, or with the viewed session's values."""
        with hold():
            self._fill_view()

    def _fill_view(self) -> None:
        session = None if self.view == ALL_SESSIONS else self.view
        self._loading = True
        if session is None:
            self._fill_widgets(self._shared_metadata())
        else:
            self._fill_widgets(
                apply_session_values(
                    metadata=self.metadata, session=session, session_values=self._session_values(session)
                )
            )
            inherited = self._inherited_metadata(session)
            self._base_scalars = parse_metadata_dict(metadata=inherited, channels=self.channels)[2]
            self._base_hardware = hardware_sections(inherited)
        visible_rows = (
            {channel.table_row_key for channel in self.channels}
            if session is None
            else {channel.table_row_key for channel in self.session_channels[session]}
        )
        for channel, card in zip(self.channels, self.channel_cards, strict=False):
            card.visible = channel.table_row_key in visible_rows
        for site_section, cards in self.recording_site_sections:
            site_section.visible = any(card.visible for card in cards)
        self.session_picker.options = self._picker_options()
        self.session_picker.value = self.view
        self._loading = False
        self._show_links()
        self._show_overrides()
        if hasattr(self, "code_editor"):
            self.show_preview()

    # ------------------------------------------------------------------------------------------------------------------
    # Column links and one session's own values, per field
    # ------------------------------------------------------------------------------------------------------------------
    def _field(self, key: str, widget: pn.widgets.Widget) -> pn.Row:
        """Wrap a single-value field with its column-link menu and its reset button."""
        self.scalar_widgets[key] = widget
        self.base_labels[key] = widget.name
        # Shown in the field's place while it is read from a column: the column's values, locked.
        display = pn.widgets.TextInput(
            name=widget.name,
            description=widget.description,
            disabled=True,
            visible=False,
            stylesheets=[sheet for sheet in widget.stylesheets if sheet == style.REQUIRED_STYLESHEET],
            **({"sizing_mode": "stretch_width"} if widget.sizing_mode == "stretch_width" else {"width": _FIELD_WIDTH}),
        )
        self.column_displays[key] = display
        # Snug against the field it belongs to.
        link_menu = pn.widgets.MenuButton(
            name="",
            icon="link",
            button_type="light",
            width=44,
            align="end",
            margin=(5, 2, 5, 0),
            stylesheets=[_LINK_MENU_STYLESHEET],
        )
        link_menu.on_click(lambda event, key=key: self._link_column(key, event.new))
        reset = pn.widgets.Button(
            name="",
            icon="arrow-back-up",
            button_type="light",
            width=36,
            align="end",
            margin=(5, 2, 5, 0),
            visible=False,
            description="Use the value shared by all sessions",
        )
        reset.on_click(lambda event, key=key: self._reset_field(key))
        self.link_menus[key] = link_menu
        self.reset_buttons[key] = reset
        widget.param.watch(lambda event: self._show_overrides(), "value")
        sizing = {"sizing_mode": "stretch_width"} if widget.sizing_mode == "stretch_width" else {}
        row = pn.Row(widget, display, link_menu, reset, margin=(0, 12, 0, 0), **sizing)
        row.visible = widget.visible
        widget.visible = True
        self.field_rows[key] = row
        return row

    def _link_column(self, key: str, column: str) -> None:
        self._commit_view()
        if column == _NO_COLUMN:
            self.column_links.pop(key, None)
        else:
            self.column_links[key] = column
        self._show_view()

    def _show_links(self) -> None:
        # Only the session table's own columns, plus any a saved link still names, are offered.
        for key, widget in self.scalar_widgets.items():
            column = self.column_links.get(key)
            columns = list(dict.fromkeys([*self.session_table_columns, *([column] if column else [])]))
            menu = self.link_menus[key]
            menu.items = [
                (f"{_LINKED_MARK if name == column else ''}Read from column '{name}'", name) for name in columns
            ] + ([None, ("Enter one value for every session", _NO_COLUMN)] if column else [])
            menu.visible = bool(columns)
            menu.button_type = "primary" if column else "light"
            display = self.column_displays[key]
            widget.visible = not column
            display.visible = bool(column)
            if column:
                display.name = f"{self.base_labels[key]} (column '{column}')"
                display.value, display.placeholder = self._column_summary(
                    column, characters=_WIDE_FIELD_CHARACTERS if display.sizing_mode else _FIELD_CHARACTERS
                )
            tip = (
                f"Read from the session table's '{column}' column: each session takes its own cell, set in the "
                "session table."
                if column
                else "Read this field from a session-table column."
            )
            menu.stylesheets = [_LINK_MENU_STYLESHEET, _hover_tip(tip)]

    def _column_summary(self, column: str, *, characters: int) -> tuple[str, str]:
        """Return what a linked field shows: the column's values for the sessions in view, and a placeholder.

        The values are listed in session order when they fit in ``characters``; otherwise the first and
        last stand for the rest, beside how many there are.
        """
        if column not in self.session_table_columns:
            return "", "this column is not in the session table"
        sessions = list(self.session_channels) if self.view == ALL_SESSIONS else [self.view]
        cells = [self.session_rows.get(session, {}).get(column, "") for session in sessions]
        values = list(dict.fromkeys(cell for cell in cells if cell))
        empty = len(cells) - sum(1 for cell in cells if cell)
        if not values:
            return "", "empty cell" if self.view != ALL_SESSIONS else "every cell is empty"
        suffix = f" ({empty} empty)" if empty else ""
        for text in (
            ", ".join(values) + suffix,
            f"{values[0]} … {values[-1]} ({len(values)} values{f', {empty} empty' if empty else ''})",
        ):
            if len(text) <= characters:
                return text, ""
        return f"{len(values)} values" + suffix, ""

    def _overridden_keys(self) -> set[str]:
        if self.view == ALL_SESSIONS:
            return set()
        current = self.get_scalars()
        return {
            key
            for key in (*self.scalar_widgets, "experimenter")
            if key not in self.column_links and _as_text(current.get(key)) != _as_text(self._base_scalars.get(key))
        }

    def _show_overrides(self) -> None:
        if self._loading:
            return
        overridden = self._overridden_keys()
        for key, widget in self.scalar_widgets.items():
            self.reset_buttons[key].visible = key in overridden
            sheets = [sheet for sheet in widget.stylesheets if sheet != _OVERRIDDEN_STYLESHEET]
            widget.stylesheets = [*sheets, _OVERRIDDEN_STYLESHEET] if key in overridden else sheets
        self.experimenter_reset.visible = "experimenter" in overridden
        self._show_hardware_override()

    def _show_hardware_override(self) -> None:
        if self._loading:
            return
        self.hardware_notice.visible = self.view != ALL_SESSIONS and (
            hardware_sections(self._form_metadata()) != self._base_hardware
        )

    def _reset_field(self, key: str) -> None:
        value = self._base_scalars.get(key, "")
        if key in ("age", "date_of_birth"):
            self.age_or_dob.value = "Date of birth" if self._base_scalars.get("date_of_birth") else "Age"
            self.age.value = self._base_scalars.get("age", "")
            self.date_of_birth.value = self._base_scalars.get("date_of_birth", "")
            return
        self._set_scalar(key, value)

    def _reset_experimenter(self) -> None:
        self._set_experimenters(self._base_scalars.get("experimenter") or [])
        self._show_overrides()

    def _reset_hardware(self) -> None:
        devices, channel_rows, _scalars = parse_metadata_dict(metadata=self._base_hardware, channels=self.channels)
        self._loading = True
        with hold():
            self._fill_hardware(devices, channel_rows)
        self._loading = False
        self._show_hardware_override()

    # ------------------------------------------------------------------------------------------------------------------
    # Session & Subject
    # ------------------------------------------------------------------------------------------------------------------
    def _build_scalar_section(self, scalars: dict) -> pn.Card:
        self.scalar_widgets: dict[str, pn.widgets.Widget] = {}
        self.base_labels: dict[str, str] = {}
        self.column_displays: dict[str, pn.widgets.TextInput] = {}
        self.link_menus: dict[str, pn.widgets.MenuButton] = {}
        self.reset_buttons: dict[str, pn.widgets.Button] = {}
        self.field_rows: dict[str, pn.Row] = {}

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
        self.experimenter_reset = pn.widgets.Button(
            name="Use the Shared Experimenters", icon="arrow-back-up", button_type="default", width=260, visible=False
        )
        self.experimenter_reset.on_click(lambda event: self._reset_experimenter())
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
        self.age_or_dob.param.watch(lambda event: (self._sync_age_dob(), self._show_overrides()), "value")
        self._sync_age_dob()

        def fields(*keys: str) -> pn.FlexBox:
            return _fields(*(self._field(key, getattr(self, key)) for key in keys))

        return pn.Card(
            style.section_box(
                "Session",
                self._field("session_description", self.session_description),
                fields("identifier", "session_start_time", "lab", "institution"),
            ),
            style.section_box(
                "Experimenter",
                self.experimenter_box,
                pn.Row(add_experimenter, self.experimenter_reset),
                note="Last name first, e.g. Doe, Jane.",
            ),
            style.section_box(
                "Subject",
                fields("subject_id", "sex", "species", "genotype", "strain"),
                self.age_or_dob,
                fields("age", "date_of_birth"),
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
        text_input.param.watch(lambda event: self._show_overrides(), "value")
        row[:] = [text_input, remove]
        self.experimenter_inputs.append(text_input)
        self.experimenter_box.append(row)

    def _remove_experimenter(self, row: pn.Row, text_input: pn.widgets.TextInput) -> None:
        if text_input in self.experimenter_inputs:
            self.experimenter_inputs.remove(text_input)
        if row in self.experimenter_box:
            self.experimenter_box.remove(row)
        self._show_overrides()

    def _set_experimenters(self, names: list[str]) -> None:
        self.experimenter_box[:] = []
        self.experimenter_inputs = []
        for name in names or [""]:
            self._add_experimenter(name)

    def _sync_age_dob(self) -> None:
        by_age = self.age_or_dob.value == "Age"
        if not self.field_rows:
            self.age.visible = by_age
            self.date_of_birth.visible = not by_age
        for key, shown in (("age", by_age), ("date_of_birth", not by_age)):
            if key in self.field_rows:
                self.field_rows[key].visible = shown

    def get_session_table_columns(self) -> dict[str, dict[str, str]]:
        """Return the session-table column each linked field is read from, by section."""
        return self._column_mapping()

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

    def _add_device(self, category_key: str, entry: dict, *, attach: bool = True) -> None:
        fields: list[tuple[FieldSpec, object]] = []  # (spec, widget or list-row)
        rows = [_fields()]
        name_widget = None
        for spec in field_specs(category_key):
            if spec.target == "insertion" and len(rows) == 1:
                rows.extend([style.subgroup_label("Fiber Insertion (optional)"), _fields()])
            widget = self._make_field_widget(spec, entry)
            for watched in getattr(widget, "_field_pair", (widget,)):
                watched.param.watch(lambda event: self._show_hardware_override(), "value")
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
        if attach:
            self.device_containers[category_key].append(card)
            self._retitle_category(category_key)
            self._show_hardware_override()

    def _remove_device(self, category_key: str, record: dict) -> None:
        if record in self.device_entry_records[category_key]:
            self.device_entry_records[category_key].remove(record)
        if record["container"] in self.device_containers[category_key]:
            self.device_containers[category_key].remove(record["container"])
        self._retitle_category(category_key)
        # Drop the removed device from every link dropdown that pointed at it.
        self.refresh_link_options()
        self._show_hardware_override()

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
            # Spec shape [2] is a numeric (min, max) pair: enforce float entry with FloatInput. The two
            # boxes share one label and fill one field's width, so the pair keeps the column grid.
            low = pn.widgets.FloatInput(
                name=label,
                value=_as_float(value, 0),
                placeholder="min",
                description=spec.doc,
                width=_RANGE_BOX_WIDTH,
                margin=(5, 0, 5, 10),
                stylesheets=_sheets(spec.required),
            )
            high = pn.widgets.FloatInput(
                name="\u00a0",
                value=_as_float(value, 1),
                placeholder="max",
                width=_RANGE_BOX_WIDTH,
                margin=(5, 10, 5, 0),
            )
            # Level with the boxes, not centered on the label and box together.
            separator = range_separator()
            separator.param.update(align="end", margin=(0, 2, 12, 2))
            row = pn.Row(low, separator, high, margin=0)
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
        self.channel_cards: list[pn.Card] = []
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
            for widget in fields.values():
                widget.param.watch(lambda event: self._show_hardware_override(), "value")
            instance_card = pn.Card(
                style.channel_role_chip(channel.role, channel.store_name),
                _fields(excitation, emission, *link_widgets),
                hide_header=True,
                sizing_mode="stretch_width",
                styles=style.ITEM_CARD_STYLES,
                stylesheets=[style.FLAT_CARD_STYLESHEET],
            )
            recording_site_to_cards.setdefault(channel.recording_site, []).append(instance_card)
            self.channel_cards.append(instance_card)

        # Each recording site's section with its channel cards, so a session view can hide the
        # channels and sites the session does not have.
        self.recording_site_sections = [
            (style.section_box(recording_site.upper(), *instance_cards), instance_cards)
            for recording_site, instance_cards in recording_site_to_cards.items()
        ]
        return pn.Card(
            *(site_section for site_section, _cards in self.recording_site_sections),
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
        """Rebuild the whole form from a saved metadata dict, showing the values shared by all sessions."""
        self.metadata = copy.deepcopy(metadata)
        self.column_links = {
            key: column
            for mapping in session_table_column_mapping(metadata).values()
            for key, column in mapping.items()
        }
        self.view = ALL_SESSIONS
        self._show_view()

    def _fill_widgets(self, metadata: dict) -> None:
        """Fill every field from a metadata dict without GuPPy-only sections."""
        devices, channel_rows, scalars = parse_metadata_dict(metadata=metadata, channels=self.channels)
        self._remember_table_identity(scalars)
        for key in self.scalar_widgets:
            self._set_scalar(key, scalars.get(key, ""))
        self.age_or_dob.value = "Date of birth" if scalars.get("date_of_birth") else "Age"
        self._set_experimenters(scalars.get("experimenter") or [])
        self._fill_hardware(devices, channel_rows)

    def _set_scalar(self, key: str, value: object) -> None:
        widget = self.scalar_widgets[key]
        value = value or ""
        if isinstance(widget, pn.widgets.Select) and value not in widget.options:
            # A value read from the session table may fall outside the offered choices; keep it visible.
            widget.options = [*widget.options, value]
        widget.value = value

    def _fill_hardware(self, devices: dict[str, list[dict]], channel_rows: list[dict]) -> None:
        # Devices: rebuilt (device link-selects are recreated by _add_device) and shown only once their
        # link dropdowns offer every device, since a browser shown a dropdown whose value is not yet
        # among its options drops the value.
        self.device_link_selects = []
        for key in CATEGORIES:
            self.device_entry_records[key] = []
            for entry in devices.get(key, []):
                self._add_device(key, entry, attach=False)
        self.refresh_link_options()
        for key in CATEGORIES:
            self.device_containers[key][:] = [record["container"] for record in self.device_entry_records[key]]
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
    def show_preview(self) -> None:
        """Show the NeuroConv-ready YAML that Save writes for the picked session, or for the first one."""
        self._commit_view()
        session = self.view if self.view != ALL_SESSIONS else next(iter(self.session_channels), None)
        if session is None:
            self.preview_note.object = self._preview_text("The file Save writes in the run folder.")
            self.code_editor.value = dumps_yaml(self._shared_metadata())
            return
        self.preview_note.object = self._preview_text(
            f"The file Save writes in the run folder of <strong>{session}</strong>, ready for NeuroConv."
            + (" Pick another session to see its file." if self.view == ALL_SESSIONS else "")
        )
        self.code_editor.value = dumps_yaml(
            session_file(
                metadata=self.metadata,
                session=session,
                channels=self.session_channels[session],
                session_values=self._session_values(session),
            )
        )

    def _preview_text(self, text: str) -> str:
        # The note's own markup, kept from help_note, around new text.
        return style.help_note(text).object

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
        # The loaded values become the shared ones; the fields read from the session table stay linked.
        self.set_from_metadata(
            {**metadata, SESSION_TABLE_COLUMNS_KEY: self._column_mapping()} if self.column_links else metadata
        )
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


def _as_text(value: object) -> object:
    """Compare a field's value with blanks and missing values counted alike."""
    if value is None:
        return ""
    if isinstance(value, list):
        return [item for item in value if item]
    return value
