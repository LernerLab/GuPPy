"""Unit tests for the channel-centric NWB metadata form widget.

``MetadataSelector`` is a Panel widget, but it is fully driveable in-process: its
values can be set in Python and its button callbacks fired synchronously
(``button.clicks += 1``), so the form logic is tested directly without a browser.
"""

import panel as pn
import pytest

from guppy.frontend.metadata_selector import (
    _OVERRIDDEN_STYLESHEET,
    MetadataSelector,
    _as_float,
    _read_widget,
)
from guppy.utils.nwb_metadata import (
    Channel,
    FieldSpec,
    build_metadata_dict,
    dumps_yaml,
)

CHANNELS = [Channel("dms", "control", "Dv1A"), Channel("dms", "signal", "Dv2A")]

# A complete device library + channel annotations that pass validation, reused by the
# round-trip tests below.
COMPLETE_DEVICES = {
    "optical_fiber_model": [{"name": "fmodel", "numerical_aperture": 0.48, "manufacturer": "Doric"}],
    "optical_fiber": [{"name": "fiber", "model": "fmodel"}],
    "excitation_source_model": [
        {"name": "smodel", "source_type": "LED", "excitation_mode": "one-photon", "manufacturer": "Thorlabs"}
    ],
    "excitation_source": [{"name": "source", "model": "smodel"}],
    "photodetector_model": [{"name": "pmodel", "detector_type": "photodiode", "manufacturer": "Newport"}],
    "photodetector": [{"name": "detector", "model": "pmodel"}],
    "indicator": [{"name": "gcamp", "label": "GCaMP6f"}],
}
COMPLETE_ROWS = [
    {
        "excitation_wavelength_in_nm": 405.0,
        "emission_wavelength_in_nm": 525.0,
        "indicator": "gcamp",
        "optical_fiber": "fiber",
        "excitation_source": "source",
        "photodetector": "detector",
    },
    {
        "excitation_wavelength_in_nm": 465.0,
        "emission_wavelength_in_nm": 525.0,
        "indicator": "gcamp",
        "optical_fiber": "fiber",
        "excitation_source": "source",
        "photodetector": "detector",
    },
]
COMPLETE_SCALARS = {
    "session_description": "RI30",
    "subject_id": "63",
    "sex": "M",
    "species": "Mus musculus",
    "experimenter": ["Doe, Jane"],
    "age": "P90D",
}


class TestMetadataSelector:
    @pytest.fixture
    def selector(self, panel_extension) -> MetadataSelector:
        return MetadataSelector(channels=CHANNELS, initial_metadata={})

    # -- Layout --------------------------------------------------------------------------------------------------------
    def test_the_form_has_no_width_cap(self, selector):
        assert selector.widget.sizing_mode == "stretch_width"
        assert selector.widget.max_width is None

    def test_each_channel_flows_its_fields_through_one_row(self, selector):
        # One wrapping row per channel, so a wide page fits all nine fields on fewer lines.
        channel_card = next(
            card for card in selector.widget if getattr(card, "title", None) == "Fiber Photometry Channels"
        )
        instance_cards = [instance for site in channel_card for instance in site if isinstance(instance, pn.Card)]

        for instance_card, record in zip(instance_cards, selector.channel_records, strict=True):
            (fields,) = [item for item in instance_card if isinstance(item, pn.FlexBox)]
            assert list(fields) == list(record["fields"].values())

    # -- Experimenter repeater -----------------------------------------------------------------------------------------
    def test_starts_with_one_blank_experimenter(self, selector):
        assert len(selector.experimenter_inputs) == 1
        assert selector.get_scalars()["experimenter"] == []

    def test_each_experimenter_is_deleted_with_the_trash_button(self, selector):
        (row,) = selector.experimenter_box
        remove = row[1]
        assert remove.icon == "trash"
        assert remove.description == "Delete this experimenter"

    def test_add_and_read_experimenters_strips_blanks(self, selector):
        selector.experimenter_inputs[0].value = "Doe, Jane"
        selector._add_experimenter("Smith, Joe")
        selector._add_experimenter("   ")  # blank -> dropped on read
        assert len(selector.experimenter_inputs) == 3
        assert selector.get_scalars()["experimenter"] == ["Doe, Jane", "Smith, Joe"]

    def test_remove_experimenter(self, selector):
        selector._add_experimenter("Smith, Joe")
        row = selector.experimenter_box[-1]
        text_input = selector.experimenter_inputs[-1]
        selector._remove_experimenter(row, text_input)
        assert text_input not in selector.experimenter_inputs
        assert row not in selector.experimenter_box

    # -- Session start time -------------------------------------------------------------------------------------------
    def test_session_start_time_round_trips_through_the_metadata_dict(self, selector):
        selector.session_start_time.value = "2018-10-30T10:33:32-05:00"
        built = build_metadata_dict(
            devices=selector.get_devices(),
            channel_rows=selector.get_channel_rows(),
            scalars=selector.get_scalars(),
            channels=CHANNELS,
        )
        selector.set_from_metadata(built)
        assert selector.session_start_time.value == "2018-10-30T10:33:32-05:00"

    def test_not_marked_required_by_default(self, selector):
        assert "session_start_time" not in selector.required_scalars
        assert selector.session_start_time.stylesheets == selector.identifier.stylesheets

    def test_marked_required_when_the_format_supplies_none(self, panel_extension):
        selector = MetadataSelector(
            channels=CHANNELS,
            initial_metadata={},
            require_session_start_time=True,
        )
        assert "session_start_time" in selector.required_scalars
        # The required mark is an extra stylesheet on top of the plain input's.
        assert selector.session_start_time.stylesheets == selector.subject_id.stylesheets
        assert len(selector.session_start_time.stylesheets) == len(selector.identifier.stylesheets) + 1

    # -- Age vs date-of-birth toggle ----------------------------------------------------------------------------------
    def test_age_branch_blanks_date_of_birth(self, selector):
        selector.age.value = "P90D"
        selector.date_of_birth.value = "2020-01-01"
        selector.age_or_dob.value = "Age"
        scalars = selector.get_scalars()
        assert scalars["age"] == "P90D"
        assert scalars["date_of_birth"] == ""

    def test_date_of_birth_branch_blanks_age(self, selector):
        selector.age.value = "P90D"
        selector.date_of_birth.value = "2020-01-01"
        selector.age_or_dob.value = "Date of birth"
        scalars = selector.get_scalars()
        assert scalars["date_of_birth"] == "2020-01-01"
        assert scalars["age"] == ""

    def test_sync_age_dob_toggles_visibility(self, selector):
        selector.age_or_dob.value = "Age"
        assert selector.field_rows["age"].visible is True
        assert selector.field_rows["date_of_birth"].visible is False
        selector.age_or_dob.value = "Date of birth"
        assert selector.field_rows["age"].visible is False
        assert selector.field_rows["date_of_birth"].visible is True

    # -- Device library ------------------------------------------------------------------------------------------------
    def test_add_device_appends_record_and_retitles(self, selector):
        selector._add_device("optical_fiber_model", {"name": "fmodel", "numerical_aperture": 0.48})
        records = selector.device_entry_records["optical_fiber_model"]
        assert len(records) == 1
        assert selector._entry_name(records[0]) == "fmodel"
        assert selector.category_sections["optical_fiber_model"][0].object == "### Optical Fiber Models  ·  1"

    def test_get_devices_returns_only_named_entries(self, selector):
        selector._add_device("optical_fiber_model", {"name": "fmodel", "numerical_aperture": 0.48})
        selector._add_device("optical_fiber_model", {})  # unnamed -> excluded from read-back
        devices = selector.get_devices()
        assert devices["optical_fiber_model"] == [{"name": "fmodel", "numerical_aperture": 0.48}]

    def test_remove_device(self, selector):
        selector._add_device("optical_fiber_model", {"name": "fmodel"})
        record = selector.device_entry_records["optical_fiber_model"][0]
        selector._remove_device("optical_fiber_model", record)
        assert selector.device_entry_records["optical_fiber_model"] == []
        assert selector.category_sections["optical_fiber_model"][0].object == "### Optical Fiber Models"

    def test_device_name_change_retitles_card(self, selector):
        selector._add_device("optical_fiber_model", {"name": "old"})
        record = selector.device_entry_records["optical_fiber_model"][0]
        name_widget = next(widget for spec, widget in record["fields"] if spec.name == "name")
        name_widget.value = "new"
        assert record["container"].title == "new"
        assert record["container"].header.object == "new"

    # -- Link-dropdown refresh -----------------------------------------------------------------------------------------
    def test_refresh_link_options_required_omits_empty_optional_keeps_it(self, selector):
        selector._add_device("optical_fiber", {"name": "fiber"})
        selector.refresh_link_options()
        # optical_fiber is a required channel link -> no empty option once a device exists.
        assert selector.channel_records[0]["fields"]["optical_fiber"].options == ["fiber"]
        # excitation_filter is optional and has no device of that category -> only the empty option.
        assert selector.channel_records[0]["fields"]["excitation_filter"].options == [""]

    def test_refresh_link_options_falls_back_when_current_value_disappears(self, selector):
        selector._add_device("optical_fiber", {"name": "fiber"})
        selector.refresh_link_options()
        select = selector.channel_records[0]["fields"]["optical_fiber"]
        select.value = "fiber"
        record = selector.device_entry_records["optical_fiber"][0]
        selector._remove_device("optical_fiber", record)  # refreshes internally
        assert select.options == [""]
        assert select.value == ""

    # -- Channel rows --------------------------------------------------------------------------------------------------
    def test_get_channel_rows_reads_wavelengths_and_links(self, selector):
        selector._add_device("optical_fiber", {"name": "fiber"})
        selector.refresh_link_options()
        fields = selector.channel_records[0]["fields"]
        fields["excitation_wavelength_in_nm"].value = 405.0
        fields["emission_wavelength_in_nm"].value = 525.0
        fields["optical_fiber"].value = "fiber"
        row = selector.get_channel_rows()[0]
        assert row["excitation_wavelength_in_nm"] == 405.0
        assert row["emission_wavelength_in_nm"] == 525.0
        assert row["optical_fiber"] == "fiber"

    # -- FiberPhotometryTable identity ---------------------------------------------------------------------------------
    def test_a_hand_edited_table_name_survives_a_rebuild(self, selector):
        # The form offers no widget for the table name, so it must be carried through rather than
        # re-emitted blank -- otherwise Build & preview silently replaces it with the default.
        built = build_metadata_dict(
            devices=COMPLETE_DEVICES, channel_rows=COMPLETE_ROWS, scalars=COMPLETE_SCALARS, channels=CHANNELS
        )
        built["FiberPhotometry"]["FiberPhotometryTable"]["name"] = "my_custom_table"
        built["FiberPhotometry"]["FiberPhotometryTable"]["description"] = "Hand-written description."

        selector.set_from_metadata(built)
        rebuilt = build_metadata_dict(
            devices=selector.get_devices(),
            channel_rows=selector.get_channel_rows(),
            scalars=selector.get_scalars(),
            channels=CHANNELS,
        )

        assert rebuilt["FiberPhotometry"]["FiberPhotometryTable"]["name"] == "my_custom_table"
        assert rebuilt["FiberPhotometry"]["FiberPhotometryTable"]["description"] == "Hand-written description."

    def test_an_unset_table_name_still_falls_back_to_the_default(self, selector):
        rebuilt = build_metadata_dict(
            devices=selector.get_devices(),
            channel_rows=selector.get_channel_rows(),
            scalars=selector.get_scalars(),
            channels=CHANNELS,
        )
        assert rebuilt["FiberPhotometry"]["FiberPhotometryTable"]["name"] == "fiber_photometry_table"

    # -- Full form round trip ------------------------------------------------------------------------------------------
    def test_set_from_metadata_round_trips_through_read_back(self, selector):
        built = build_metadata_dict(
            devices=COMPLETE_DEVICES, channel_rows=COMPLETE_ROWS, scalars=COMPLETE_SCALARS, channels=CHANNELS
        )
        selector.set_from_metadata(built)

        scalars = selector.get_scalars()
        assert scalars["session_description"] == "RI30"
        assert scalars["subject_id"] == "63"
        assert scalars["sex"] == "M"
        assert scalars["species"] == "Mus musculus"
        assert scalars["experimenter"] == ["Doe, Jane"]
        assert scalars["age"] == "P90D"

        # Rebuilding from the form's read-back must reproduce the original metadata exactly.
        rebuilt = build_metadata_dict(
            devices=selector.get_devices(),
            channel_rows=selector.get_channel_rows(),
            scalars=selector.get_scalars(),
            channels=CHANNELS,
        )
        assert rebuilt == built

    # -- Alert + path --------------------------------------------------------------------------------------------------
    def test_session_description_is_sized_by_the_browser_to_its_text(self, selector):
        assert selector.session_description.resizable is False
        assert (
            ":host textarea { field-sizing: content; min-height: 3lh; resize: vertical; }"
            in selector.session_description.stylesheets
        )

    def test_a_collapsed_device_card_keeps_its_bottom_buffer_inside_its_body(self, selector):
        selector._add_device("optical_fiber", {"name": "fiber"})
        (record,) = selector.device_entry_records["optical_fiber"]
        card = record["container"]
        assert "padding-bottom" not in card.styles
        assert card[0].styles == {"padding-bottom": "12px"}

    def test_alert_is_hidden_until_there_is_something_to_report(self, selector):
        assert selector.alert.visible is False
        selector.set_alert_message("####Alert !! \n something missing", is_error=True)
        assert selector.alert.visible is True
        selector.set_alert_message("#### No alerts !!", is_error=False)
        assert selector.alert.visible is False

    def test_cards_use_the_homepage_card_and_section_styles(self, selector):
        core_card = selector.widget[4]
        assert core_card.title == "Core NWB Metadata"
        assert core_card.styles == {"background": "WhiteSmoke"}
        assert [section[0].object for section in core_card] == ["### Session", "### Experimenter", "### Subject"]
        category_section = selector.category_sections["optical_fiber"]
        assert isinstance(category_section, pn.WidgetBox)
        assert category_section.styles["background"] == "White"
        assert category_section.styles["border"] == "1px solid #C8CCD0"

    def test_a_range_is_one_field_wide_under_one_label(self, selector):
        selector._add_device("photodetector_model", {"name": "pmodel", "wavelength_range_in_nm": [400.0, 700.0]})
        (record,) = selector.device_entry_records["photodetector_model"]
        (range_row,) = [widget for spec, widget in record["fields"] if spec.is_list]
        low, high = range_row._field_pair

        assert (low.name, low.value, high.name, high.value) == ("Wavelength Range (nm)", 400.0, "\u00a0", 700.0)
        # Two 144px boxes and the 12px dash between them span one 300px field.
        assert (low.width, high.width) == (144, 144)

    def test_each_device_is_a_flat_card_with_a_darker_border_and_a_semibold_title(self, selector):
        selector._add_device("optical_fiber", {"name": "fiber"})
        (record,) = selector.device_entry_records["optical_fiber"]
        card = record["container"]
        assert card.styles["border"] == "1px solid #ADB5BD"
        assert card.header_background == "#F1F3F5"
        assert card.stylesheets == [":host { box-shadow: none !important; }"]
        assert card.header.styles == {"font-size": "14px", "font-weight": "600", "color": "#212529"}

    def test_enumerated_values_show_title_case_names(self, selector):
        selector._add_device("virus_injection", {"hemisphere": "left"})

        (record,) = selector.device_entry_records["virus_injection"]
        hemisphere = next(widget for spec, widget in record["fields"] if spec.name == "hemisphere")
        assert hemisphere.options == {"Left": "left", "Right": "right"}
        assert hemisphere.value == "left"

    def test_set_alert_message_colors_errors_red(self, selector):
        selector.set_alert_message("####Alert !! \n something missing", is_error=True)
        assert selector.alert.alert_type == "danger"

    def test_set_alert_message_colors_success_green(self, selector):
        selector.set_alert_message("#### No alerts !!", is_error=False)
        assert selector.alert.alert_type == "success"

    def test_set_alert_message_severity_does_not_key_off_the_message_text(self, selector):
        # Severity used to be inferred from the substring "Alert", so a success message that
        # happened to contain it rendered red.
        selector.set_alert_message("#### Loaded metadata from Alert.yaml", is_error=False)
        assert selector.alert.alert_type == "success"
        selector.set_alert_message("#### something went wrong", is_error=True)
        assert selector.alert.alert_type == "danger"

    def test_set_path_updates_widget(self, selector):
        selector.set_path("/tmp/nwb_metadata.yaml")
        assert selector.path.value == "/tmp/nwb_metadata.yaml"

    # -- File upload ---------------------------------------------------------------------------------------------------
    def test_on_file_upload_populates_form(self, selector):
        built = build_metadata_dict(
            devices=COMPLETE_DEVICES, channel_rows=COMPLETE_ROWS, scalars=COMPLETE_SCALARS, channels=CHANNELS
        )
        selector.load_existing.filename = "other_session.yaml"
        # Setting the FileInput value fires the registered _on_file_upload watcher.
        selector.load_existing.value = dumps_yaml(built).encode("utf-8")
        assert "Loaded metadata from other_session.yaml" in selector.alert.object
        assert selector.get_scalars()["session_description"] == "RI30"

    def test_on_file_upload_reports_invalid_yaml(self, selector):
        selector.load_existing.value = b"*undefined_alias"
        assert "Could not read uploaded YAML" in selector.alert.object
        assert selector.alert.alert_type == "danger"

    def test_on_file_upload_no_value_is_noop(self, selector):
        before = selector.alert.object
        selector.load_existing.value = b""  # falsy -> early return, nothing changes
        selector._on_file_upload(event=None)
        assert selector.alert.object == before

    # -- Callback wiring -----------------------------------------------------------------------------------------------
    def test_attach_callbacks_fires_on_button_click(self, selector):
        calls = []
        selector.attach_callbacks({"save": lambda event: calls.append("save")})
        selector.save.clicks += 1
        assert calls == ["save"]


class TestColumnLinks:
    @pytest.fixture
    def selector(self, panel_extension) -> MetadataSelector:
        return MetadataSelector(
            channels=CHANNELS,
            initial_metadata={"SessionTableColumns": {"Subject": {"sex": "sex"}}},
            session_table_columns=["animal", "sex"],
        )

    def test_a_saved_link_is_shown_on_its_field(self, selector):
        assert selector.get_session_table_columns() == {"Subject": {"sex": "sex"}}
        display = selector.column_displays["sex"]
        assert (selector.sex.visible, display.visible, display.disabled) == (False, True, True)
        assert display.name == "Sex (column 'sex')"
        assert selector.link_menus["sex"].button_type == "primary"
        assert selector.link_menus["subject_id"].button_type == "light"

    def test_every_single_value_field_can_be_linked(self, selector):
        assert list(selector.link_menus) == [
            "session_description",
            "identifier",
            "session_start_time",
            "lab",
            "institution",
            "subject_id",
            "sex",
            "species",
            "genotype",
            "strain",
            "age",
            "date_of_birth",
        ]

    def test_the_menu_offers_each_column_checks_the_linked_one_and_offers_unlinking(self, selector):
        assert selector.link_menus["lab"].items == [
            ("Read from column 'animal'", "animal"),
            ("Read from column 'sex'", "sex"),
        ]
        assert selector.link_menus["sex"].items == [
            ("Read from column 'animal'", "animal"),
            ("\u2713 Read from column 'sex'", "sex"),
            None,
            ("Enter one value for every session", "__no_column__"),
        ]

    def test_picking_a_column_links_the_field(self, selector):
        selector.link_menus["session_start_time"].clicked = "animal"

        assert selector.get_session_table_columns() == {
            "NWBFile": {"session_start_time": "animal"},
            "Subject": {"sex": "sex"},
        }
        assert selector.session_start_time.visible is False
        assert selector.column_displays["session_start_time"].visible is True

    def test_unlinking_restores_the_field(self, selector):
        selector.link_menus["sex"].clicked = "__no_column__"

        assert selector.get_session_table_columns() == {}
        assert (selector.sex.visible, selector.column_displays["sex"].visible) == (True, False)

    def test_a_column_the_table_no_longer_has_stays_offered(self, panel_extension):
        selector = MetadataSelector(
            channels=CHANNELS,
            initial_metadata={"SessionTableColumns": {"Subject": {"subject_id": "mouse"}}},
            session_table_columns=["animal"],
        )

        assert selector.link_menus["subject_id"].items[:2] == [
            ("Read from column 'animal'", "animal"),
            ("\u2713 Read from column 'mouse'", "mouse"),
        ]

    def test_without_columns_no_field_offers_a_link(self, panel_extension):
        selector = MetadataSelector(channels=CHANNELS, initial_metadata={})

        assert not any(menu.visible for menu in selector.link_menus.values())

    def test_loading_metadata_replaces_the_links(self, selector):
        selector.set_from_metadata({"SessionTableColumns": {"Subject": {"subject_id": "animal"}}})

        assert selector.get_session_table_columns() == {"Subject": {"subject_id": "animal"}}


TWO_SITES = [Channel("dms", "signal", "Dv1A"), Channel("dls", "signal", "Dv2A")]


class TestSessionPicker:
    """Two sessions: m1 records dms only, m2 both sites; the subject is read from the table."""

    @pytest.fixture
    def selector(self, panel_extension) -> MetadataSelector:
        return MetadataSelector(
            channels=TWO_SITES,
            initial_metadata={
                "NWBFile": {"session_description": "Shared", "lab": "Lerner Lab"},
                "Subject": {"subject_id": "fallback", "species": "Mus musculus"},
                "SessionTableColumns": {"Subject": {"subject_id": "animal"}},
            },
            session_table_columns=["animal"],
            session_channels={"m1/day1": TWO_SITES[:1], "m2/day1": TWO_SITES},
            session_rows={"m1/day1": {"animal": "M1"}, "m2/day1": {"animal": ""}},
        )

    def test_one_session_needs_no_picker(self, panel_extension):
        selector = MetadataSelector(channels=CHANNELS, initial_metadata={}, session_channels={"m1/day1": CHANNELS})

        assert selector.widget[3].visible is False

    def test_the_picker_offers_all_sessions_then_each_session(self, selector):
        assert selector.widget[3].visible is True
        assert selector.session_picker.options == {
            "All sessions": "__all_sessions__",
            "m1/day1": "m1/day1",
            "m2/day1": "m2/day1",
        }

    def test_all_sessions_show_a_linked_columns_values_locked(self, selector):
        display = selector.column_displays["subject_id"]

        assert (display.value, display.disabled) == ("M1 (1 empty)", True)

    def test_a_locked_field_keeps_its_own_help_and_the_link_button_explains_the_link(self, selector):
        assert selector.column_displays["subject_id"].description == selector.subject_id.description
        assert "Read from the session table's 'animal' column" in selector.link_menus["subject_id"].stylesheets[-1]
        assert "Read this field from a session-table column." in selector.link_menus["lab"].stylesheets[-1]

    def test_too_many_values_to_list_show_the_first_and_last(self, panel_extension):
        sessions = [f"sub-{number:02d}/day1" for number in range(1, 11)]
        selector = MetadataSelector(
            channels=CHANNELS,
            initial_metadata={"SessionTableColumns": {"Subject": {"subject_id": "animal"}}},
            session_table_columns=["animal"],
            session_channels={session: CHANNELS for session in sessions},
            session_rows={session: {"animal": session.split("/")[0]} for session in sessions},
        )

        assert selector.column_displays["subject_id"].value == "sub-01 … sub-10 (10 values)"

    def test_values_too_long_for_first_and_last_are_counted(self, panel_extension):
        times = ["2018-10-30T10:33:32-05:00", "2018-10-31T10:41:07-05:00"]
        selector = MetadataSelector(
            channels=CHANNELS,
            initial_metadata={"SessionTableColumns": {"NWBFile": {"session_start_time": "start"}}},
            session_table_columns=["start"],
            session_channels={"m1/day1": CHANNELS, "m1/day2": CHANNELS},
            session_rows={"m1/day1": {"start": times[0]}, "m1/day2": {"start": times[1]}},
        )

        assert selector.column_displays["session_start_time"].value == "2 values"

    def test_a_session_shows_its_own_cell_in_a_linked_field(self, selector):
        selector.session_picker.value = "m1/day1"

        assert selector.column_displays["subject_id"].value == "M1"
        assert selector.lab.value == "Lerner Lab"

    def test_links_are_chosen_only_with_all_sessions_picked(self, selector):
        assert selector.link_menus["subject_id"].disabled is False

        selector.session_picker.value = "m1/day1"
        assert (selector.link_menus["subject_id"].disabled, selector.link_menus["lab"].disabled) == (True, True)

        selector.session_picker.value = "__all_sessions__"
        assert selector.link_menus["subject_id"].disabled is False

    def test_in_a_session_the_link_button_says_where_to_change_a_linked_value(self, selector):
        selector.session_picker.value = "m1/day1"

        assert "Change this session's value in the session table" in selector.link_menus["subject_id"].stylesheets[-1]
        assert "with All sessions picked" in selector.link_menus["lab"].stylesheets[-1]

    def test_an_empty_cell_shows_as_empty(self, selector):
        selector.session_picker.value = "m2/day1"

        display = selector.column_displays["subject_id"]
        assert (display.value, display.placeholder) == ("", "empty cell")

    def test_a_linked_field_keeps_no_shared_value(self, selector):
        assert "subject_id" not in selector.get_metadata()["Subject"]

    def test_a_session_shows_only_its_own_channels(self, selector):
        selector.session_picker.value = "m1/day1"
        assert [card.visible for card in selector.channel_cards] == [True, False]

        selector.session_picker.value = "__all_sessions__"
        assert [card.visible for card in selector.channel_cards] == [True, True]

    def test_a_value_changed_for_one_session_is_kept_for_it_alone(self, selector):
        selector.session_picker.value = "m1/day1"
        selector.lab.value = "Visiting Lab"
        selector.session_picker.value = "m2/day1"

        assert selector.lab.value == "Lerner Lab"
        assert selector.get_metadata()["SessionOverrides"] == {"m1/day1": {"NWBFile": {"lab": "Visiting Lab"}}}
        assert selector.session_picker.options["m1/day1  (own values)"] == "m1/day1"

    def test_a_changed_field_is_outlined_and_can_be_reset(self, selector):
        selector.session_picker.value = "m1/day1"
        assert selector.reset_buttons["lab"].visible is False

        selector.lab.value = "Visiting Lab"
        assert selector.reset_buttons["lab"].visible is True
        assert _OVERRIDDEN_STYLESHEET in selector.lab.stylesheets

        selector.reset_buttons["lab"].clicks += 1
        assert selector.lab.value == "Lerner Lab"
        assert selector.reset_buttons["lab"].visible is False
        assert "SessionOverrides" not in selector.get_metadata()

    def test_changing_a_shared_value_reaches_sessions_without_their_own(self, selector):
        selector.lab.value = "New Lab"
        selector.session_picker.value = "m2/day1"

        assert selector.lab.value == "New Lab"

    def test_changed_devices_make_the_session_keep_its_own_devices_and_channels(self, selector):
        selector.session_picker.value = "m2/day1"
        assert selector.hardware_notice.visible is False

        selector.channel_records[1]["fields"]["excitation_wavelength_in_nm"].value = 470.0
        assert selector.hardware_notice.visible is True
        overrides = selector.get_metadata()["SessionOverrides"]["m2/day1"]
        assert overrides["FiberPhotometry"]["FiberPhotometryTable"]["rows"]["dls_signal"] == {
            "location": "dls",
            "excitation_wavelength_in_nm": 470.0,
        }

    def test_the_shared_devices_and_channels_can_be_restored(self, selector):
        selector.session_picker.value = "m2/day1"
        selector.channel_records[1]["fields"]["excitation_wavelength_in_nm"].value = 470.0

        selector.hardware_reset.clicks += 1

        assert selector.hardware_notice.visible is False
        assert selector.channel_records[1]["fields"]["excitation_wavelength_in_nm"].value is None
        assert "SessionOverrides" not in selector.get_metadata()

    def test_loading_metadata_returns_to_all_sessions(self, selector):
        selector.session_picker.value = "m1/day1"

        selector.set_from_metadata({"SessionOverrides": {"m2/day1": {"NWBFile": {"lab": "Other"}}}})

        assert selector.session_picker.value == "__all_sessions__"
        assert selector.get_metadata()["SessionOverrides"] == {"m2/day1": {"NWBFile": {"lab": "Other"}}}


class TestAsFloat:
    def test_none_and_blank_return_none(self):
        assert _as_float(None) is None
        assert _as_float("") is None
        assert _as_float("   ") is None

    def test_coerces_scalar(self):
        assert _as_float("3.5") == 3.5
        assert _as_float(2) == 2.0

    def test_list_index_extraction(self):
        assert _as_float([1.0, 2.0], 0) == 1.0
        assert _as_float([1.0, 2.0], 1) == 2.0

    def test_index_out_of_range_or_not_a_list_returns_none(self):
        assert _as_float([1.0], 1) is None
        assert _as_float("not-a-list", 0) is None


class TestReadWidget:
    def test_link_target_returns_value_or_none(self):
        spec = FieldSpec("model", True, "doc", "text", False, "self", link_target="optical_fiber_model")
        assert _read_widget(spec, _StubWidget(value="fmodel")) == "fmodel"
        assert _read_widget(spec, _StubWidget(value="")) is None

    def test_list_pair_returns_floats_or_none(self):
        spec = FieldSpec("location", False, "doc", "float", True, "self")
        present = _StubRow(_StubWidget(value=1.0), _StubWidget(value=2.0))
        assert _read_widget(spec, present) == [1.0, 2.0]
        missing = _StubRow(_StubWidget(value=None), _StubWidget(value=2.0))
        assert _read_widget(spec, missing) is None

    def test_float_returns_raw(self):
        spec = FieldSpec("numerical_aperture", True, "doc", "float", False, "self")
        assert _read_widget(spec, _StubWidget(value=0.48)) == 0.48

    def test_float_coerces_a_whole_number_away_from_int(self):
        # A FloatInput hands back an int when the entered value is whole, and the ndx constructors
        # reject an int outright ("incorrect type for 'depth_in_mm'"), so the read-back must coerce.
        spec = FieldSpec("depth_in_mm", False, "doc", "float", False, "insertion")
        value = _read_widget(spec, _StubWidget(value=2))
        assert value == 2.0
        assert isinstance(value, float)

    def test_float_blank_stays_none(self):
        spec = FieldSpec("depth_in_mm", False, "doc", "float", False, "insertion")
        assert _read_widget(spec, _StubWidget(value=None)) is None

    def test_text_blank_returns_none(self):
        spec = FieldSpec("serial_number", False, "doc", "text", False, "self")
        assert _read_widget(spec, _StubWidget(value="OF1")) == "OF1"
        assert _read_widget(spec, _StubWidget(value="  ")) is None


class _StubWidget:
    """A minimal stand-in for a Panel input widget (only ``.value`` is read)."""

    def __init__(self, value):
        self.value = value


class _StubRow:
    """A stand-in for the (min, max) FloatInput pair row read via ``_field_pair``."""

    def __init__(self, low, high):
        self._field_pair = (low, high)
