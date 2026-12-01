import json

import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from research import run_grid as rg  # noqa: E402
from research.synth import make_bars  # noqa: E402

SMALL = {**rg.FIXED, "n_null": 3, "splits": 4}


def test_spec_hash_is_stable_and_changes_with_the_design():
    assert rg.spec_hash() == rg.spec_hash()
    assert rg.spec_hash() != rg.spec_hash(horizons=(10, 20))
    assert rg.spec_hash() != rg.spec_hash(fixed={**rg.FIXED, "min_conf": 0.1})


def test_grid_runs_once_and_counts_every_cell_as_a_trial(tmp_path):
    frames = {"SYN": make_bars(1500, 0.0, seed=5)}
    res = rg.run_grid(frames, tmp_path, horizons=(10, 20), widths=(2.0, 3.0), fixed=SMALL,
                      log=lambda *_: None)
    assert res["n_trials"] == 4 and len(res["cells"]) == 4
    assert all("net_returns" not in c["primary"] for c in res["cells"])
    assert res["spec_hash"] == rg.spec_hash(horizons=(10, 20), widths=(2.0, 3.0), fixed=SMALL)
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["n_trials"] == 4 and "| symbol |" in (tmp_path / "results.md").read_text()
    # pure noise must not be promoted
    assert res["passing_cells"] == []
    with pytest.raises(SystemExit):  # pre-registration: no silent second run
        rg.run_grid(frames, tmp_path, horizons=(10,), widths=(2.0,), fixed=SMALL)