"""Q1, Q2, Q5-Q10 and the browser rules [B] (checked by hand under Q9): evidence files exist."""
import re
from importlib.metadata import version
from helpers import WEB, ROOT

LOGS = WEB / "test_logs"
B_RULES = ("A7", "A8", "D2", "D3", "D4", "D5", "D7", "D8", "D9", "D10")


def test_Q1_Q2_red_run_saved_before_each_green_run():
    for n in range(1, 6):
        red, green = LOGS / f"step{n}_red.txt", LOGS / f"step{n}_green.txt"
        assert red.exists() and green.exists(), n
        assert re.search(r"failed|error", red.read_text(encoding="utf-8"), re.I), n


def test_Q5_unit_page_and_golden_tests_exist():
    for d in ("unit", "pages", "golden"):
        assert list((WEB / "tests" / d).glob("test_*.py")), d


def test_Q8_versions_pinned_and_installed():
    req = (WEB / "requirements.txt").read_text(encoding="utf-8")
    for pkg, v in (("streamlit", "1.56.0"), ("plotly", "6.7.0")):
        assert f"{pkg}=={v}" in req and version(pkg) == v


def test_Q6_blind_tests_written_from_requirements_only():                  # done in build step 6
    assert list((WEB / "tests_blind").glob("test_*.py")) and (WEB / "AMBIGUITIES_WEB.md").exists()


def test_Q7_review_recorded():                                              # done in build step 6
    assert (WEB / "REVIEW_WEB.md").exists()


def test_Q9_D3_D5_D8_D9_D10_manual_browser_checklist_complete():           # done in build step 6
    sheet = (LOGS / "manual_checklist.md").read_text(encoding="utf-8")
    for rule in B_RULES:
        assert re.search(rf"^\| {rule} \|.*\| PASS \|", sheet, re.M), rule
    assert list((LOGS / "screens").glob("*.png"))


def test_Q10_readme_updated_for_the_website():                              # done in build step 6
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    row = next(l for l in readme.splitlines() if l.startswith("| `website/`"))
    assert "No code yet" not in row and "phase 1" in row
