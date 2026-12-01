import socket
from pathlib import Path
from unittest.mock import patch

import panel as pn

from guppy.frontend.frontend_utils import (
    browser_root,
    default_root_path,
    scanPortsAndFind,
)


def test_scan_ports_and_find_returns_integer_in_range():
    port = scanPortsAndFind()
    assert isinstance(port, int)
    assert 5000 <= port <= 5200


def test_scan_ports_and_find_retries_occupied_port():
    """A drawn port that is already bound is rejected, and the search draws again."""
    # The draw is patched rather than left random: the function redraws uniformly from the whole
    # range, so a real retry may legitimately land on the port it just rejected. Fixing the
    # sequence is what makes "it kept going" assertable at all.
    drawn_ports = iter([5000, 5000, 5001])
    occupied_ports = {5000}

    def mock_connect_ex(self, address):
        return 0 if address[1] in occupied_ports else 1  # 0 means the port answered, so it is taken

    with (
        patch("guppy.frontend.frontend_utils.randint", lambda start, end: next(drawn_ports)),
        patch.object(socket.socket, "connect_ex", mock_connect_ex),
    ):
        result = scanPortsAndFind()

    assert result == 5001
    assert next(drawn_ports, None) is None, "expected all three draws to be consumed"


class TestBrowserRoot:
    def test_is_the_top_of_the_start_folders_filesystem(self, tmp_path):
        assert Path(browser_root(path=str(tmp_path))) == Path(tmp_path.anchor)

    def test_a_picker_rooted_there_keeps_a_selection_on_the_start_folders_drive(self, panel_extension, tmp_path):
        # On Windows the working directory can be on another drive than the home folder, and a
        # picker rooted at "/" (the working directory's drive) dropped the selection.
        selected = tmp_path / "session1"
        selected.mkdir()
        start = default_root_path()
        selector = pn.widgets.FileSelector(start, root_directory=browser_root(path=start))

        selector.value = [str(selected)]

        assert selector.value == [str(selected)]
