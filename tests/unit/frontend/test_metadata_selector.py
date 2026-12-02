"""Unit tests for the channel-centric NWB metadata form widget.

``MetadataSelector`` is a Panel widget, but it is fully driveable in-process: its
values can be set in Python and its button callbacks fired synchronously
(``button.clicks += 1``), so the form logic is tested directly without a browser.
"""

import panel as pn
import pytest

from guppy.frontend.metadata_selector import MetadataSelector, _as_float, _read_widget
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
        assert selector.age.visible is True
        assert selector.date_of_birth.visible is False
        selector.age_or_dob.value = "Date of birth"
        assert selector.age.visible is False
        assert selector.date_of_birth.visible is True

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

    # -- YAML editor + alert + path -----------------------------------------------------------------------------------
    def test_yaml_editor_round_trip(self, selector):
        metadata = {"NWBFile": {"lab": "Lerner"}}
        selector.set_yaml(metadata)
        assert selector.get_yaml() == metadata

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
        core_card = selector.widget[3]
        assert core_card.title == "Core NWB Metadata"
        assert core_card.styles == {"background": "WhiteSmoke"}
        assert [section[0].object for section in core_card] == ["### Session", "### Experimenter", "### Subject"]
        category_section = selector.category_sections["optical_fiber"]
        assert isinstance(category_section, pn.WidgetBox)
        assert category_section.styles["background"] == "White"
        assert category_section.styles["border"] == "1px solid #C8CCD0"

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
        selector.attach_callbacks(
            {
                "build_config": lambda event: calls.append("build"),
                "save": lambda event: calls.append("save"),
            }
        )
        selector.build_config.clicks += 1
        selector.save.clicks += 1
        assert calls == ["build", "save"]


class TestValuesThatDifferBySession:
    @pytest.fixture
    def selector(self, panel_extension) -> MetadataSelector:
        return MetadataSelector(
            channels=CHANNELS,
            initial_metadata={"SessionTableColumns": {"Subject": {"sex": "sex"}}},
            session_table_columns=["animal", "sex"],
        )

    def test_a_saved_mapping_is_selected(self, selector):
        assert selector.per_session_selects[("Subject", "sex")].value == "sex"
        assert selector.get_session_table_columns() == {"Subject": {"sex": "sex"}}

    def test_picking_a_column_adds_it_to_the_mapping(self, selector):
        selector.per_session_selects[("NWBFile", "session_start_time")].value = "animal"

        assert selector.get_session_table_columns() == {
            "NWBFile": {"session_start_time": "animal"},
            "Subject": {"sex": "sex"},
        }

    def test_a_column_the_table_no_longer_has_stays_shown(self, panel_extension):
        selector = MetadataSelector(
            channels=CHANNELS,
            initial_metadata={"SessionTableColumns": {"Subject": {"subject_id": "mouse"}}},
            session_table_columns=["animal"],
        )

        select = selector.per_session_selects[("Subject", "subject_id")]
        assert select.options == ["", "animal", "mouse"]
        assert select.value == "mouse"

    def test_loading_metadata_replaces_the_mapping(self, selector):
        selector.set_from_metadata({"SessionTableColumns": {"Subject": {"subject_id": "animal"}}})

        assert selector.get_session_table_columns() == {"Subject": {"subject_id": "animal"}}

    def test_a_field_read_from_the_table_says_so_in_its_placeholder(self, selector):
        selector.per_session_selects[("Subject", "subject_id")].value = "animal"
        assert selector.subject_id.placeholder == "from session-table column 'animal'"

        selector.per_session_selects[("Subject", "subject_id")].value = ""
        assert selector.subject_id.placeholder == ""

    def test_the_preview_carries_the_mapping(self, selector):
        assert selector.get_yaml()["SessionTableColumns"] == {"Subject": {"sex": "sex"}}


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
