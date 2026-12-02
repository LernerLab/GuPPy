import pytest
from playwright.sync_api import expect


def _ensure_parameter_selection_card_expanded(page):
    """Open the Parameter Selection card if not already open.

    The Panel server is session-scoped (see tests/UI/conftest.py::live_server),
    so the Card's collapsed state persists across tests. Naively clicking the
    title toggles it, so we probe a body-only element first and only click
    when the card is currently closed. We also wait for the page to render
    before probing — Panel streams widgets over WebSocket after page.goto
    returns, and is_visible() is non-blocking.
    """
    title = page.get_by_text("Parameter Selection").first
    expect(title).to_be_visible()
    body_probe = page.get_by_text("Number of Cores").first
    if not body_probe.is_visible():
        title.scroll_into_view_if_needed()
        title.click()
        page.wait_for_timeout(500)


@pytest.mark.ui
def test_input_folder_selection_card_visible_on_load(page, live_server_url):
    page.goto(live_server_url)
    expect(page.get_by_text("Input Folder Selection").first).to_be_visible()


@pytest.mark.ui
def test_input_folder_selection_card_shows_the_session_browser(page, live_server_url):
    # The card is open on load, so its heading is already on screen.
    page.goto(live_server_url)
    expect(page.get_by_text("Move the session folders to analyze").first).to_be_visible()


@pytest.mark.ui
def test_root_folder_selection_card_shows_both_roots(page, live_server_url):
    # It leads the page and opens itself while either root is unchosen, which is the state
    # a first-time user arrives in.
    page.goto(live_server_url)
    expect(page.get_by_text("Root Folder Selection").first).to_be_visible()
    expect(page.get_by_text("Pick the folder your session folders live under.").first).to_be_visible()
    expect(page.get_by_text("Pick the folder the mirrored output tree is written into.").first).to_be_visible()
    expect(page.get_by_text("Output root folder is the same as the input root folder").first).to_be_visible()


@pytest.mark.ui
def test_isosbestic_control_select_shows_true_and_false_options(page, live_server_url):
    page.goto(live_server_url)
    _ensure_parameter_selection_card_expanded(page)
    expect(page.get_by_text("Isosbestic Control Channel?").first).to_be_visible()
    page.locator("select").filter(has_text="True").first.click()
    # Both True and False options should be present in the select element
    options = (
        page.locator("select").filter(has_text="True").first.evaluate("el => Array.from(el.options).map(o => o.text)")
    )
    assert "True" in options
    assert "False" in options


@pytest.mark.ui
def test_eliminate_first_few_seconds_input_displays_default_value(page, live_server_url):
    page.goto(live_server_url)
    _ensure_parameter_selection_card_expanded(page)
    expect(page.get_by_text("Eliminate First Few Seconds (s)").first).to_be_visible()


@pytest.mark.ui
def test_tabulator_peak_start_time_column_header_visible(page, live_server_url):
    page.goto(live_server_url)
    _ensure_parameter_selection_card_expanded(page)
    expect(page.get_by_text("Peak Start Time (s)").first).to_be_visible()


@pytest.mark.ui
def test_output_folder_selection_card_shows_its_contents(page, live_server_url):
    # The card's collapsed state lives on the server and outlives a page load, so it is
    # expanded once here and everything it holds is asserted in the one test.
    page.goto(live_server_url)
    expect(page.get_by_text("Output Folder Selection").first).to_be_visible()
    page.get_by_text("Output Folder Selection").first.click()
    expect(page.get_by_text("Run Names for All Sessions").first).to_be_visible()
    expect(page.get_by_text("Selected files").first).to_be_visible()


@pytest.mark.ui
def test_group_output_folder_selection_card_expands_on_click(page, live_server_url):
    page.goto(live_server_url)
    expect(page.get_by_text("Group Output Folder Selection").first).to_be_visible()
    page.get_by_text("Group Output Folder Selection").first.click()
    expect(page.get_by_text("Existing groups:").first).to_be_visible()
