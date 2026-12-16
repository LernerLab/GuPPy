from pathlib import Path

import pandas as pd
import pytest

PSTH_TIMESTAMPS = [-1.0, 0.0, 1.0]
PSTH_ERROR = [0.5, 0.5, 0.5]


@pytest.fixture
def make_psth_output_folder(tmp_path):
    """Return a factory writing an output folder with step 4's PSTH results for one recording site, ``dms`` by default.

    Each event's result file holds two trials equal to ``mean``, the time axis ``PSTH_TIMESTAMPS``, ``mean`` itself
    and the standard error ``PSTH_ERROR``.
    """

    def make(
        name: str,
        *,
        events: list[str],
        mean: list[float],
        metrics: tuple[str, ...] = ("z_score",),
        recording_site: str = "dms",
    ) -> Path:
        folder = tmp_path / name
        folder.mkdir(parents=True)
        store_ids = ["Dv1A", "Dv2A", *[f"Prt{i}" for i in range(len(events))]]
        store_labels = [f"control_{recording_site}", f"signal_{recording_site}", *events]
        (folder / "storesList.csv").write_text(f"{','.join(store_ids)}\n{','.join(store_labels)}\n")
        for metric in metrics:
            for event in events:
                result = pd.DataFrame(
                    {"0.5": mean, "1.5": mean, "timestamps": PSTH_TIMESTAMPS, "mean": mean, "err": PSTH_ERROR}
                )
                result.to_hdf(folder / f"{event}_{recording_site}_{metric}_{recording_site}.h5", key="df", mode="w")
        return folder

    return make
