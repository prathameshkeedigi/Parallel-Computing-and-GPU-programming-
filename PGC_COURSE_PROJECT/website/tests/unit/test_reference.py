"""WG3, WG9, W7.1 data: reference values and claims are still written in their source files."""
import re
from core import loaders
from helpers import ROOT


def _norm(s):
    return re.sub(r"\s+", " ", s)


def test_WG3_reference_values_exist_at_source_line():
    for r in loaders.reference_values().itertuples():
        line = (ROOT / r.source_file).read_text(encoding="utf-8").splitlines()[r.source_line - 1]
        assert f"{r.value:,}" in line or f"{r.value}" in line, r.id


def test_WG3_unrerunnable_values_carry_the_note():
    ref = loaders.reference_values().set_index("id")
    for rid in ("AGEING_PBF", "ISOLATION_UNDER"):
        assert "cannot be re-run" in ref.loc[rid, "note"]


def test_WG9_claims_copied_from_readme():
    readme = _norm((ROOT / "README.md").read_text(encoding="utf-8"))
    c = loaders.claims()
    assert set(c["kind"]) == {"can", "cannot"}
    for t in c["text"]:
        assert _norm(t) in readme, t
