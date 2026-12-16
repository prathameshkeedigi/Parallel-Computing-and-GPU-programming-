"""D2, D6, D11, D14, D16, D17: design tokens and their link to config.toml (DESIGN_WEB 6)."""
import re
import tomllib
from design import tokens as T
from helpers import WEB, contrast, hue

SCALE = {4, 8, 16, 24, 32, 48, 64}


def test_D2_spacing_on_scale():
    assert set(T.SPACE) == SCALE
    for v in (T.CARD_PAD, T.CARD_GAP, T.SECTION_GAP, T.PAGE_TOP):
        assert v in SCALE
    assert T.SECTION_GAP >= 48


def test_D4_D7_type_and_target_sizes():
    assert T.BASE_FONT == 16 and T.MIN_FONT == 14 and min(T.HEADINGS) > T.BASE_FONT
    assert T.CONTROL_MIN >= 44


def test_D6_text_contrast():
    C = T.COLORS
    for fg, bg, need in T.CONTRAST_PAIRS:
        assert contrast(C[fg], C[bg]) >= need, (fg, bg)
    for _, _, fg, bg in T.LABELS.values():
        assert contrast(fg, bg) >= 4.5


def test_D11_neutrals_share_brand_hue():
    for k, v in T.COLORS.items():
        if v.upper() != "#FFFFFF" and not v.startswith("rgba"):
            assert 238 <= hue(v) <= 247, k


def test_D14_policy_palette_is_the_validated_one():
    line = (WEB / "design" / "palette_validation.txt").read_text(encoding="utf-8").splitlines()[1]
    validated = re.findall(r"#[0-9a-fA-F]{6}", line)
    assert list(T.POLICY_COLORS.values())[:6] == validated
    assert len(set(T.POLICY_COLORS.values())) == len(T.POLICY_COLORS)


def test_D16_motion_limits():
    assert T.MOTION["transition_ms"] <= 300 and T.MOTION["frame_ms"] > T.MOTION["transition_ms"]


def test_D17_config_toml_matches_tokens():
    cfg = tomllib.loads((WEB / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    C = T.COLORS
    assert cfg["base"] == "light"
    assert cfg["primaryColor"] == C["brand"] and cfg["backgroundColor"] == C["bg_page"]
    assert cfg["secondaryBackgroundColor"] == C["bg_subtle"] and cfg["textColor"] == C["text_primary"]
    assert cfg["borderColor"] == C["border_strong"]          # widget borders identify controls (>= 3:1)
    assert cfg["baseFontSize"] == T.BASE_FONT
    assert cfg["chartCategoricalColors"] == list(T.POLICY_COLORS.values())
