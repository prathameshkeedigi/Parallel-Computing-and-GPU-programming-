"""G2 (W3.2, F1, F2): the website's own lab-trace mapping reproduces simulator/validation_dual.csv."""
import hashlib
import pytest
from helpers import ROOT
from core import loaders, sim_runner as S

VD = ROOT / "simulator" / "validation_dual.csv"
ROWS = loaders.validation_dual().to_dict("records")


def test_W3_2_startup_and_default_prediction():
    from core import lab_trace as T
    assert round(T.STARTUP, 4) == 2.5737 and round(T.PRED_DEFAULT, 4) == 4.1957


@pytest.mark.parametrize("row", ROWS, ids=lambda r: f"{r['policy']}-seed{r['seed']}")
def test_W3_2_G2_reproduces_validation_dual_row(row):
    m = S.run_lab(int(row["seed"]), row["policy"]).metrics
    assert (round(m["avg_jct"], 2), round(m["makespan"], 2)) == (row["sim_avg_jct"], row["sim_makespan"])


def test_W3_2_has_all_12_rows():
    assert len(ROWS) == 12


def test_WG4_running_the_mapping_leaves_validation_dual_unchanged():
    before = hashlib.sha256(VD.read_bytes()).hexdigest()
    S.run_lab(1, "fifo")
    assert hashlib.sha256(VD.read_bytes()).hexdigest() == before
