"""WG6: limit and setup sentences are copied word for word from their source file (README or DESIGN_WEB)."""
import re
from helpers import ROOT
from core import loaders

NEEDED = {"FAIR_HW", "FAIR_FAIRNESS", "FAIR_RULE", "FAIR_LIMITS", "SLOWDOWN_RULE", "FIRST_REASON",
          "HELIOS_LIMIT", "HYPOTHESIS", "CONCLUSION_OPEN", "EXAMPLE_LIMIT"}


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"\*\*|`", "", s)).strip()


def test_WG6_texts_are_copied_from_their_source():
    for r in loaders.texts().itertuples():
        assert norm(r.text) in norm((ROOT / r.source_file).read_text(encoding="utf-8")), r.id


def test_WG6_every_needed_text_exists():
    assert NEEDED <= set(loaders.texts().id)
