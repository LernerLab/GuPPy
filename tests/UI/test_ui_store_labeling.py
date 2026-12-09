import socket
import time

import panel as pn
import pytest
from playwright.sync_api import expect

from guppy.frontend.frontend_utils import scanPortsAndFind
from guppy.orchestration.store_labeling import build_store_labeling_template


@pytest.fixture(scope="session")
def store_labeling_server_url(panel_extension, ui_base_dir, tmp_path_factory):
    """Serve the Label Stores page on a free local port.

    Yields the base URL of the running server.
    """
    temporary_folder = tmp_path_factory.mktemp("store_labeling_session")
    # The page resolves run folders from the roots; pointing both at the session's parent
    # puts this session's runs inside it.
    root = str(temporary_folder.parent)
    template = build_store_labeling_template(
        events=["Dv1A", "Dv1B"],
        flags=[],
        session_folders=[str(temporary_folder)],
        inputParameters={"input_root_folder": root, "output_root_folder": root},
    )
    port = scanPortsAndFind()
    pn.serve(template, port=port, show=False, threaded=True)

    for _ in range(50):
        try:
            connection = socket.create_connection(("localhost", port), timeout=0.1)
            connection.close()
            break
        except OSError:
            time.sleep(0.05)

    yield f"http://localhost:{port}"

    pn.state.kill_all_servers()


@pytest.mark.ui
def test_page_title_contains_label_stores_gui(page, store_labeling_server_url):
    page.goto(store_labeling_server_url)
    expect(page.get_by_text("Select Stores").first).to_be_visible()
    assert "Label Stores" in page.title()


@pytest.mark.ui
def test_stores_to_repeat_checkbox_visible(page, store_labeling_server_url):
    page.goto(store_labeling_server_url)
    expect(page.get_by_text("Stores to Repeat").first).to_be_visible()


@pytest.mark.ui
def test_select_stores_button_visible(page, store_labeling_server_url):
    page.goto(store_labeling_server_url)
    expect(page.get_by_role("button", name="Select Stores")).to_be_visible()


# TODO: Debug this test
# @pytest.mark.ui
# def test_show_selected_configuration_button_visible(page, store_labeling_server_url):
#     page.goto(store_labeling_server_url)
#     expect(page.get_by_role("button", name="Show Selected Configuration")).to_be_visible()


@pytest.mark.ui
def test_save_button_visible(page, store_labeling_server_url):
    page.goto(store_labeling_server_url)
    expect(page.get_by_role("button", name="Save").first).to_be_visible()


@pytest.mark.ui
def test_selected_stores_label_visible(page, store_labeling_server_url):
    page.goto(store_labeling_server_url)
    expect(page.get_by_text("Selected Stores").first).to_be_visible()


@pytest.mark.ui
def test_overwrite_mode_choices_visible(page, store_labeling_server_url):
    page.goto(store_labeling_server_url)
    expect(page.get_by_text("Create new run", exact=True).first).to_be_visible()
    expect(page.get_by_text("Overwrite existing run", exact=True).first).to_be_visible()
