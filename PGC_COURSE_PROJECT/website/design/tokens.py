"""All design values (DESIGN_WEB.md section 6). The only place for colours and pixel sizes (D1)."""

SPACE = (4, 8, 16, 24, 32, 48, 64)
CARD_PAD, CARD_GAP, SECTION_GAP, PAGE_TOP = 24, 24, 48, 32
MAX_WIDTH, RADIUS, BUTTON_RADIUS = 1440, 12, 8   # v4 L1: use wide screens
BASE_FONT, MIN_FONT, HEADINGS, CONTROL_MIN = 16, 14, (40, 28, 22), 44
LINE_CH, FOCUS_W, BORDER_W = 80, 2, 1                     # 60ch of the "0" glyph keeps prose and captions at <= 75 characters (D4); ring (D8)
FONT, CODE_FONT = '"Source Sans 3", sans-serif', '"Source Code Pro", monospace'   # D5: codes in Source Code Pro

COLORS = {
    "brand": "#4338CA", "brand_hover": "#3730A3",
    "bg_page": "#F7F7FB", "bg_card": "#FFFFFF", "bg_subtle": "#EEEEF6",
    "border": "#DCDCE8", "border_strong": "#76768F",
    "text_primary": "#17172A", "text_secondary": "#4A4A63", "text_muted": "#5F5F78",
}
SHADOW = "rgba(67, 56, 202, 0.08)"

# (foreground, background, minimum ratio): WCAG 2.2 text 4.5, UI parts 3.0
CONTRAST_PAIRS = [
    ("text_primary", "bg_page", 4.5), ("text_primary", "bg_card", 4.5), ("text_secondary", "bg_card", 4.5),
    ("text_secondary", "bg_page", 4.5), ("text_muted", "bg_subtle", 4.5), ("text_muted", "bg_card", 4.5),
    ("bg_card", "brand", 4.5), ("bg_card", "brand_hover", 4.5), ("border_strong", "bg_card", 3.0),
]

# evidence labels (WG5): id -> (words, icon, text colour, background)
LABELS = {
    "measured": ("Measured on real GPUs", ":material/memory:", "#0B6B2E", "#E6F4EA"),
    "simulated": ("Simulated", ":material/model_training:", "#3730A3", "#ECEBFB"),
    "helios": ("Simulated on real trace (Helios)", ":material/dataset:", "#5B2A86", "#F1E8F8"),
    "upper_bound": ("Upper bound (true runtime)", ":material/vertical_align_top:", "#7A4B00", "#FDF1DC"),
    "not_fair": ("Not fair (first lab run)", ":material/warning:", "#A61B1B", "#FBE7E7"),
    "validation": ("Validation", ":material/fact_check:", "#0F5F66", "#E3F3F4"),
}

# policy colours (D14): validated order, see design/palette_validation.txt
POLICY_COLORS = {
    "fifo": "#257de0", "sjf": "#f47230", "backfill": "#00b894", "qssf": "#f2a600",
    "pbf": "#ee7fac", "befifo": "#008a17", "qssf_be": "#6a4ce2",
}

MOTION = {"frame_ms": 800, "transition_ms": 300, "easing": "cubic-in-out"}


def css():
    """Shared CSS, applied through st-key-* classes only (D17)."""
    c = COLORS
    labels = "\n".join(f'[class*="st-key-label_{k}"] {{color: {fg}; background: {bg}; border-radius: {BUTTON_RADIUS}px; '
                        f'padding: {SPACE[0]}px {SPACE[2]}px;}}' for k, (_, _, fg, bg) in LABELS.items())
    return f"""<style>
.st-key-page {{max-width: {MAX_WIDTH}px; margin: 0 auto; padding-top: {PAGE_TOP}px; gap: {CARD_GAP}px;}}
.st-key-page p {{max-width: {LINE_CH}ch;}}
.st-key-page [role="tab"] {{padding: 0 {SPACE[1]}px;}}
:focus-visible {{outline: {FOCUS_W}px solid {c['brand']} !important; outline-offset: {FOCUS_W}px;}}
.st-key-page [data-baseweb="select"] > div, .st-key-page label[data-baseweb="checkbox"] {{min-height: {CONTROL_MIN}px; align-items: center;}}
[class*="st-key-card"], [class*="st-key-nav_"], [class*="st-key-note_"] {{background: {c['bg_card']}; border: 1px solid {c['border']};
  border-radius: {RADIUS}px; padding: {CARD_PAD}px; box-shadow: 0 4px 16px {SHADOW};}}
[class*="st-key-highlight"] {{background: {c['bg_subtle']}; border-radius: {RADIUS}px; padding: {CARD_PAD}px;}}
[class*="st-key-numtable"] table {{font-variant-numeric: tabular-nums;}}
[class*="st-key-section"] {{margin-top: {SECTION_GAP - CARD_GAP}px;}}
.st-key-page button {{min-height: {CONTROL_MIN}px; white-space: nowrap;}}
{labels}
</style>"""


def css_vars():
    """D1 (v2): every token as a CSS variable; written to web/src/tokens.css by `python -m design.tokens`."""
    v = {f"space-{i + 1}": f"{x}px" for i, x in enumerate(SPACE)}
    v.update({"card-pad": f"{CARD_PAD}px", "card-gap": f"{CARD_GAP}px", "section-gap": f"{SECTION_GAP}px",
              "page-top": f"{PAGE_TOP}px", "max-width": f"{MAX_WIDTH}px", "radius": f"{RADIUS}px",
              "button-radius": f"{BUTTON_RADIUS}px", "base-font": f"{BASE_FONT}px", "min-font": f"{MIN_FONT}px",
              "control-min": f"{CONTROL_MIN}px", "line-ch": f"{LINE_CH}ch", "focus-w": f"{FOCUS_W}px",
              "border-w": f"{BORDER_W}px", "font": FONT, "code-font": CODE_FONT, "shadow": SHADOW,
              "transition-ms": f"{MOTION['transition_ms']}ms"})
    v.update({f"h{i + 1}": f"{x}px" for i, x in enumerate(HEADINGS)})
    v.update({f"c-{k.replace('_', '-')}": c for k, c in COLORS.items()})
    for k, (_, _, fg, bg) in LABELS.items():
        v.update({f"label-{k.replace('_', '-')}-fg": fg, f"label-{k.replace('_', '-')}-bg": bg})
    v.update({f"policy-{k.replace('_', '-')}": c for k, c in POLICY_COLORS.items()})
    body = "\n".join(f"  --{k}: {x};" for k, x in v.items())
    return f"/* Generated from design/tokens.py by `python -m design.tokens`. Do not edit (D1). */\n:root {{\n{body}\n}}\n"


if __name__ == "__main__":
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "web" / "src" / "tokens.css"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(css_vars(), encoding="utf-8", newline="\n")
    print(out)
