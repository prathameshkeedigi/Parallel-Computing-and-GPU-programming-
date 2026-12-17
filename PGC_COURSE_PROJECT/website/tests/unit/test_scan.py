"""D1, D17, WG1, WG9 and F1: source scans (DESIGN_WEB 9)."""
import ast
import re
from helpers import WEB, code_files

APP_DIRS = ("core", "ui", "pages", "api")


def _src():
    files = list(code_files(*APP_DIRS)) + [WEB / "app.py"]
    return [(f, f.read_text(encoding="utf-8")) for f in files if f.exists()]


def test_D1_no_colour_or_px_outside_design():
    for f, s in _src():
        assert not re.search(r"#[0-9a-fA-F]{6}\b|\d+px", s), f


def test_D17_no_internal_selectors():
    for f, s in _src() + [(WEB / "design" / "tokens.py", (WEB / "design" / "tokens.py").read_text(encoding="utf-8"))]:
        assert not re.search(r"data-testid|st-emotion|\.css-|stApp|stMain", s), f


def test_WG1_S2_no_digits_in_page_text():
    for f in list(code_files("pages")) + [WEB / "api" / "views.py"]:
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not re.search(r"\d", node.value), (f, node.value)


def test_WG9_no_banned_phrases():
    banned = [b.strip() for b in (WEB / "data" / "banned_phrases.txt").read_text(encoding="utf-8").splitlines()
              if b.strip() and not b.startswith("#")]
    texts = _src() + [(f, f.read_text(encoding="utf-8")) for f in (WEB / "data").glob("*.csv")
             if f.name != "claims.csv"]   # claims.csv holds the "cannot claim" list itself
    for f, s in texts:
        if f.name == "industry.py":   # the Industry page names the real Kueue tool on purpose (P4)
            continue
        for b in banned:
            assert not re.search(b, s, re.I), (f, b)


def test_WG4_never_imports_validate_dual():
    """F1: importing simulator/validate_dual.py rewrites validation_dual.csv."""
    for f, s in _src():
        assert not re.search(r"^\s*(import|from)\s+[\w.]*validate_dual", s, re.M), f
