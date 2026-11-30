"""Static frontend ES module import/export, HTML ID wiring, and WCAG AA contrast contract."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = REPO_ROOT / "src" / "web" / "static"
JS_DIR = STATIC_DIR / "js"


def _srgb_channel(c: int) -> float:
    v = c / 255.0
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return 0.2126 * _srgb_channel(r) + 0.7152 * _srgb_channel(g) + 0.0722 * _srgb_channel(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = _luminance(fg), _luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_every_js_import_resolves_to_an_existing_module_and_export() -> None:
    export_re = re.compile(r"export\s+(?:async\s+)?(?:function|const|let|class)\s+([A-Za-z0-9_$]+)")
    import_re = re.compile(r"import\s*\{([^}]+)\}\s*from\s*['\"](\./[^'\"]+)['\"]")

    exports_by_file: dict[Path, set[str]] = {}
    js_files = sorted(JS_DIR.glob("*.js"))
    assert len(js_files) == 5

    for jf in js_files:
        text = jf.read_text(encoding="utf-8")
        exports_by_file[jf.resolve()] = set(export_re.findall(text))
        # Ensure zero blocking window.alert() calls in frontend code.
        assert "alert(" not in text, f"Blocking alert() found in {jf.name}"

    for jf in js_files:
        text = jf.read_text(encoding="utf-8")
        for match in import_re.finditer(text):
            names = [n.strip().split(" as ")[0].strip() for n in match.group(1).split(",") if n.strip()]
            target = (jf.parent / match.group(2)).resolve()
            assert target in exports_by_file, f"{jf.name} imports missing file {match.group(2)}"
            for sym in names:
                assert sym in exports_by_file[target], f"{jf.name} imports missing export {sym} from {target.name}"


def test_every_byId_lookup_in_js_exists_in_index_html_and_no_emojis() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    byid_re = re.compile(r"byId\(\s*['\"]([^'\"]+)['\"]\s*\)")

    for jf in JS_DIR.glob("*.js"):
        text = jf.read_text(encoding="utf-8")
        for ref_id in byid_re.findall(text):
            assert ref_id in html_ids, f"{jf.name} references #${ref_id} which is missing in index.html"

    for banned_emoji in ("📁", "🎯", "🌐", "🔑", "📭", "👁", "🙈"):
        assert banned_emoji not in html


def test_css_theme_tokens_meet_wcag_aa_contrast_and_cover_required_states() -> None:
    css = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    tokens = dict(re.findall(r"--([a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})", css))
    assert _contrast_ratio(tokens["text-primary"], tokens["bg-surface"]) >= 7.0
    assert _contrast_ratio(tokens["text-secondary"], tokens["bg-surface"]) >= 4.5
    assert _contrast_ratio("#ffffff", tokens["accent"]) >= 4.5

    for required_selector in (".drop-zone.picking", ".log-line.info", ".log-line.warn", ".log-line.stage-error"):
        assert required_selector in css, f"Missing required CSS selector: {required_selector}"
