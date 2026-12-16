"""Shared test helpers (no rules here)."""
import colorsys
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent


def contrast(a, b):
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted([lum(a), lum(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def hue(h):
    r, g, b = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return colorsys.rgb_to_hls(r, g, b)[0] * 360


def code_files(*subdirs):
    for d in subdirs:
        yield from (WEB / d).rglob("*.py")
