"""v2/v3 web client checks on web/ (REQUIREMENTS_WEB D1, D17, S2, S5, S6)."""
import json
import re

from design import tokens
from helpers import WEB

W = WEB / "web"
SRC = W / "src"


def code_files():
    return [f for f in SRC.rglob("*") if f.suffix in (".ts", ".tsx") and ".test." not in f.name]


def test_D1_tokens_css_is_generated_from_tokens_py():
    assert (SRC / "tokens.css").read_text(encoding="utf-8") == tokens.css_vars()


def test_D1_D17_styles_use_token_variables_only():
    css = (SRC / "styles.css").read_text(encoding="utf-8")
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|\d+px", css), "raw colour or px value in styles.css"
    assert not re.search(r"\.(st-|css-|plotly|js-plotly)", css), "third-party class selector"


def test_D17_no_inline_styles_in_components():
    for f in code_files():
        assert "style=" not in f.read_text(encoding="utf-8"), f


def test_S2_no_digits_in_string_literals_or_jsx_text():
    for f in code_files():
        lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("import ")]
        s = "\n".join(lines)
        for lit in re.findall(r"\"[^\"\n]*\"|'[^'\n]*'|`[^`]*`", s):
            assert not re.search(r"\d", lit), (f, lit)
        for txt in re.findall(r">([^<>{}=;()]*)</", s):
            assert not re.search(r"\d", txt), (f, txt)


def test_S5_no_outside_urls():
    files = [W / "index.html"] + [f for f in SRC.rglob("*") if f.is_file() and f.suffix in (".ts", ".tsx", ".css", ".html")]
    for f in files:
        assert not re.search(r"https?://", f.read_text(encoding="utf-8")), f


def test_S6_allowed_packages_exact_versions_and_lockfile():
    pkg = json.loads((W / "package.json").read_text(encoding="utf-8"))
    allowed = {"react", "react-dom", "react-router-dom", "plotly.js-dist-min", "@fontsource/source-sans-3",
               "@fontsource/source-code-pro", "lucide-react"}
    dev = {"vite", "@vitejs/plugin-react", "typescript", "vitest", "@testing-library/react",
           "@testing-library/jest-dom", "jsdom", "@types/react", "@types/react-dom"}
    assert set(pkg["dependencies"]) <= allowed and set(pkg["devDependencies"]) <= dev
    for v in {**pkg["dependencies"], **pkg["devDependencies"]}.values():
        assert re.fullmatch(r"\d+\.\d+\.\d+", v), v
    assert (W / "package-lock.json").exists()
