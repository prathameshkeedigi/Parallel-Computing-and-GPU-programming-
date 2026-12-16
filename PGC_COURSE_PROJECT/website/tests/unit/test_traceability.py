"""Q3: every rule in scope has at least one test whose name carries its ID (phase gate)."""
import re
from helpers import WEB

LATER = ("W3.", "W5.", "W6.", "W7.", "W8.")     # pages built in phases 2 and 3


def test_Q3_every_phase1_rule_has_a_test():
    req = (WEB / "REQUIREMENTS_WEB.md").read_text(encoding="utf-8")
    ids = set(re.findall(r"\*\*((?:WP|WG|W|A|D|Q|S|V)\d+(?:\.\d+)?)", req))
    scope = {i for i in ids if not i.startswith(LATER) and not i.startswith("WP")}
    names = " ".join(re.findall(r"def (test_\w+)", " ".join(
        f.read_text(encoding="utf-8") for f in (WEB / "tests").rglob("test_*.py"))))
    web = WEB / "web" / "src"                                    # Vitest names: test("A7_...") (v2)
    names += " " + " ".join("test_" + n for f in web.rglob("*.test.tsx") if web.exists()
                            for n in re.findall(r"""\btest\(["'](\w+)""", f.read_text(encoding="utf-8")))
    missing = sorted(i for i in scope if not re.search(rf"test_(\w*_)?{i.replace('.', '_')}(_|$)", names))
    assert not missing, missing
