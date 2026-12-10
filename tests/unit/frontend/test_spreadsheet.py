from pathlib import Path

from guppy.frontend.spreadsheet import Spreadsheet


class TestSpreadsheet:
    def test_bundle_is_shipped_so_the_grid_loads_offline(self):
        bundle = Path(Spreadsheet._bundle_path)

        assert bundle.name == "spreadsheet.bundle.js"
        assert "jspreadsheet" in bundle.read_text()

    def test_stylesheets_are_shipped(self):
        module_folder = Path(Spreadsheet._module_path)

        for stylesheet in Spreadsheet._stylesheets:
            assert (module_folder / stylesheet).is_file()
