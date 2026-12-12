import socket
import time

import pandas as pd
import panel as pn
import pytest
from playwright.sync_api import expect

from guppy.frontend.frontend_utils import scanPortsAndFind
from guppy.frontend.group_labeling import GroupLabelingPage
from guppy.utils.session_table import write_session_table


@pytest.fixture(scope="module")
def group_labeling_url(panel_extension, tmp_path_factory):
    """Serve a Label Groups page over two sessions whose table has a ``sex`` column, its last."""
    input_root = tmp_path_factory.mktemp("data")
    output_root = tmp_path_factory.mktemp("analysis")
    write_session_table(
        output_root_folder=str(output_root), table=pd.DataFrame({"session": ["mouse1", "mouse2"], "sex": ["", ""]})
    )

    def build_page():
        return GroupLabelingPage(
            input_root_folder=str(input_root),
            output_root_folder=str(output_root),
            session_folders=[str(input_root / "mouse1"), str(input_root / "mouse2")],
            selected_runs={},
            group_by=pn.widgets.MultiChoice(name="Group By", options=[], value=[]),
            unit_of_analysis=pn.widgets.Select(name="Unit of Analysis", options=["Session"], value="Session"),
        ).build_template()

    port = scanPortsAndFind()
    server = pn.serve({"/": build_page}, port=port, show=False, threaded=True)
    # The server thread starts listening a moment after pn.serve returns.
    for _ in range(50):
        try:
            connection = socket.create_connection(("localhost", port), timeout=0.1)
            connection.close()
            break
        except OSError:
            time.sleep(0.05)
    yield f"http://localhost:{port}"
    server.stop()
    server.join()


@pytest.mark.ui
def test_typing_into_a_cell_of_the_last_column_keeps_every_letter(page, group_labeling_url):
    page.goto(group_labeling_url)
    cell = page.locator('td[data-x="3"][data-y="0"]')
    expect(cell).to_be_visible()

    cell.click()
    page.keyboard.type("female", delay=50)
    page.keyboard.press("Enter")

    expect(cell).to_have_text("female")
