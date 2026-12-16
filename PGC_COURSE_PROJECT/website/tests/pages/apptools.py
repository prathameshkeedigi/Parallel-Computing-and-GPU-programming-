"""Helpers for page tests: run a page through app.py and read blocks by their key."""
import re
from streamlit.testing.v1 import AppTest
from helpers import WEB

PAGES = ("pages/home.py", "pages/schedulers.py", "pages/lab.py")


def run(page=None):
    at = AppTest.from_file(str(WEB / "app.py"), default_timeout=60).run()
    if page:
        at.switch_page(page).run()
    assert not at.exception, at.exception
    return at


def walk(node):
    for c in getattr(node, "children", {}).values():
        yield c
        yield from walk(c)


def key_of(block):
    m = re.match(r"\$\$ID-[0-9a-f]+-(.+)", getattr(getattr(block, "proto", None), "id", "") or "")
    return m.group(1) if m else None


def blocks(at, prefix):
    """{key: block} for blocks whose key starts with prefix."""
    return {k: b for b in walk(at.main) if (k := key_of(b)) and k.startswith(prefix)}


def text(node):
    """All visible text under a node, in order (markdown, captions, table cells)."""
    out = []
    for c in walk(node):
        try:
            v = getattr(c, "value", None)
        except KeyError:              # charts: AppTest reads .value from session state; they carry no text
            v = None
        if isinstance(v, str):
            out.append(v)
        elif hasattr(v, "to_string"):
            out.append(v.to_string())
        elif type(c).__name__ == "Table":
            out.append(str(c.proto))
    return "\n".join(out)
