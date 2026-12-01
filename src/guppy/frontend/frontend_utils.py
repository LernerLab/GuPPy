import logging
import socket
from pathlib import Path
from random import randint

logger = logging.getLogger(__name__)


def default_root_path() -> str:
    """Starting directory for the GUI's directory pickers before a root folder is chosen.

    Returns
    -------
    str
        The user's home directory.
    """
    return str(Path.home())


def browser_root(*, path: str) -> str:
    """Return the top of the filesystem a directory picker starting at ``path`` can browse.

    This is ``/`` on Linux and macOS, and the drive holding ``path`` (e.g. ``C:\\``) on Windows,
    which has no single root above its drives.

    Parameters
    ----------
    path : str
        The directory the picker starts in.

    Returns
    -------
    str
        The picker's root directory.
    """
    return Path(path).anchor


# Ports that all major browsers refuse to connect to (ERR_UNSAFE_PORT).
# Defined in the WHATWG Fetch Standard (https://fetch.spec.whatwg.org/#bad-port),
# a cross-browser spec maintained by Apple, Google, Mozilla, and Microsoft.
_CHROME_UNSAFE_PORTS = {5060, 5061}


def scanPortsAndFind(start_port: int = 5000, end_port: int = 5200, host: str = "127.0.0.1") -> int:
    """Find an available TCP port by randomly sampling the given range.

    Skips ports that browsers refuse to connect to (Chrome unsafe-port list)
    and ports that are already bound.

    Parameters
    ----------
    start_port : int, optional
        Lower bound of the port range to search (inclusive). Default is 5000.
    end_port : int, optional
        Upper bound of the port range to search (inclusive). Default is 5200.
    host : str, optional
        Host address to probe. Default is ``"127.0.0.1"``.

    Returns
    -------
    int
        An available port number within ``[start_port, end_port]``.
    """
    while True:
        port = randint(start_port, end_port)
        if port in _CHROME_UNSAFE_PORTS:
            continue
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.001)  # Set timeout to avoid long waiting on closed ports
        result = sock.connect_ex((host, port))
        if result == 0:  # If the connection is successful, the port is open
            continue
        else:
            break

    return port


# Width of the DANDI panels' widgets inside the Input Folder Selection card.
DANDI_PANEL_WIDTH = 950

# Panel's default button type renders as pale grey on white, which reads as page background
# rather than as something to click. The navigation and dismiss buttons take this solid grey
# instead: unmistakably a button, and distinct from the blue and green of the primary actions
# beside them. The declarations need !important to beat the design's own button rules.
SECONDARY_BUTTON_STYLESHEET = """
.bk-btn {
    background-color: #6c757d !important;
    border-color: #6c757d !important;
    color: #ffffff !important;
    font-weight: 400 !important;
}
.bk-btn:hover {
    background-color: #5c636a !important;
    border-color: #565e64 !important;
    color: #ffffff !important;
}
"""
