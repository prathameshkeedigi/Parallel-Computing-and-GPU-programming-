"""Q9 helper: measures the [B] rules (A7, A8, D2, D3, D4, D5, D7, D8, D9, D10) in the installed Chrome and saves
screenshots. Not part of the test suite (OD2 still open). Run from website/: python test_logs/browser_check.py
Writes test_logs/browser_check.json and test_logs/screens/*.png. Starts and stops its own Streamlit server."""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parents[1]
LOGS, PORT = WEB / "test_logs", 8599
URL = f"http://localhost:{PORT}"
PAGES = {"home": "/", "schedulers": "/schedulers", "lab": "/lab"}
WIDTHS = (1440, 1024, 768, 390)

MEASURE = r"""() => {
  const W = innerWidth, page = document.querySelector('.st-key-page');
  const vis = e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const all = [...page.querySelectorAll('*')].filter(vis);
  const cs = e => getComputedStyle(e);
  // D9: anything past the right edge that is not inside its own scroll box; page-wide sideways scrollers
  const out = all.filter(e => e.getBoundingClientRect().right > W + 1).filter(e => {
    for (let a = e.parentElement; a; a = a.parentElement) {
      const ox = cs(a).overflowX;
      if (ox !== 'visible' && a.getBoundingClientRect().right <= W + 1) return false;
    }
    return true; }).map(e => e.tagName + '.' + String(e.className).slice(0, 40));
  const sideways = [...document.querySelectorAll('*')].filter(e => {
    const s = cs(e); return (s.overflowX === 'auto' || s.overflowX === 'scroll') && e.clientWidth >= W * 0.9
      && e.scrollWidth > e.clientWidth + 1; }).length + (document.documentElement.scrollWidth > W + 1 ? 1 : 0);
  // D3
  const kids = [...page.children].filter(vis);
  const lefts = [...new Set(kids.map(e => Math.round(e.getBoundingClientRect().left)))];
  const textNotLeft = all.filter(e => e.tagName === 'P' && !e.closest('button') && !e.closest('[role=tab]') && !e.closest('td, th')
      && ['center', 'right'].includes(cs(e).textAlign)).length;
  const tds = all.filter(e => e.tagName === 'TD' && /^-?[\d.,]+$/.test(e.innerText.trim()));
  const numNotRight = tds.filter(e => cs(e).textAlign !== 'right').length;
  // D2
  const cards = kids.filter(e => /st-key-(card|highlight|note_)/.test(e.className) || e.querySelector(':scope > [class*="st-key-card"], :scope > [class*="st-key-highlight"], :scope > [class*="st-key-note_"]'));
  const boxes = [...page.querySelectorAll('[class*="st-key-card_"], [class*="st-key-highlight"]')].filter(vis);
  const pads = [...new Set(boxes.map(e => cs(e).paddingTop + '/' + cs(e).paddingLeft))];
  const gaps = [];
  for (let i = 1; i < kids.length; i++) gaps.push(Math.round(kids[i].getBoundingClientRect().top - kids[i-1].getBoundingClientRect().bottom));
  // D4
  const texty = all.filter(e => [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim()));
  const sizes = texty.map(e => parseFloat(cs(e).fontSize)), weights = texty.map(e => parseInt(cs(e).fontWeight));
  const ps = all.filter(e => e.tagName === 'P' && e.closest('[data-testid]') && e.innerText.length > 40 && !e.closest('button'));
  const cpl = ps.map(e => { const lh = parseFloat(cs(e).lineHeight) || parseFloat(cs(e).fontSize) * 1.6;
      const lines = Math.max(1, Math.round(e.getBoundingClientRect().height / lh)); return Math.round(e.innerText.length / lines); });
  const body = all.filter(e => e.tagName === 'P' && !e.closest('button') && !e.closest('[role=tab]') && !e.closest('small') && !e.closest('[data-testid="stCaptionContainer"]'));
  // D5
  const numTables = [...page.querySelectorAll('[class*="st-key-numtable"] table')].filter(vis);
  const tab = numTables.filter(t => !cs(t).fontVariantNumeric.includes('tabular-nums')).length;
  const codeCells = all.filter(e => (e.tagName === 'TD') && e.closest('[class*="st-key-numtable"]') && e.dataset.codecol === '1');
  const idFonts = [...new Set([...page.querySelectorAll('[class*="st-key-numtable"] table')].flatMap(t => {
      const head = [...t.querySelectorAll('thead th')].map(h => h.innerText.trim());
      const idx = head.findIndex(h => h === 'Job' || h === 'Seed');
      if (idx < 0) return [];
      return [...t.querySelectorAll('tbody tr')].slice(0, 2).map(r => cs(r.children[idx]).fontFamily); }))];
  // D7, D10
  const btns = all.filter(e => e.tagName === 'BUTTON');
  const short = btns.filter(e => e.getBoundingClientRect().height < 44).map(e => (e.innerText || e.getAttribute('aria-label') || '').trim().slice(0, 30) + ':' + Math.round(e.getBoundingClientRect().height));
  const controls = [...page.querySelectorAll('[data-baseweb="select"] > div, label[data-baseweb="checkbox"]')].filter(vis);
  const shortCtl = controls.filter(e => e.getBoundingClientRect().height < 44).map(e => (e.innerText || '').trim().slice(0, 30) + ':' + Math.round(e.getBoundingClientRect().height));
  const tiny = [...btns, ...controls].filter(e => { const r = e.getBoundingClientRect(); return r.height < 24 || r.width < 24; }).length;
  const wrapped = btns.flatMap(b => [...b.querySelectorAll('p')]).filter(p => {
      const lh = parseFloat(cs(p).lineHeight) || parseFloat(cs(p).fontSize) * 1.6;
      return p.getBoundingClientRect().height > lh * 1.5; }).map(p => p.innerText.slice(0, 30));
  return {page_width: Math.round(page.getBoundingClientRect().width), lefts, text_not_left: textNotLeft,
          numeric_cells: tds.length, numeric_not_right: numNotRight,
          card_padding: pads, gaps_between_blocks: gaps,
          min_font_px: Math.min(...sizes), min_weight: Math.min(...weights),
          body_font_px: [...new Set(body.map(e => cs(e).fontSize))], max_chars_per_line: Math.max(0, ...cpl),
          tables: numTables.length, tables_without_tabular_nums: tab, id_seed_fonts: idFonts,
          buttons: btns.length, buttons_under_44: short, controls_under_44: shortCtl, under_24: tiny,
          wrapped_button_labels: wrapped, outside_right_edge: out.slice(0, 10), page_sideways_scroll: sideways};
}"""

FOCUS = r"""() => { const e = document.activeElement, s = getComputedStyle(e);
  const outline = s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0;
  return {tag: e.tagName, text: (e.innerText || e.getAttribute('aria-label') || '').trim().slice(0, 30),
          visible: outline || s.boxShadow !== 'none', outline: s.outlineStyle + ' ' + s.outlineWidth, shadow: s.boxShadow}; }"""

CURRENT = r"""() => { const g = document.querySelector('.js-plotly-plot');
  return g && g._fullLayout.sliders ? g._fullLayout.sliders[0].active : null; }"""

FPS = r"""() => new Promise(res => { let n = 0; const t0 = performance.now();
  const f = () => { n++; if (performance.now() - t0 < 3000) requestAnimationFrame(f); else res(n / ((performance.now() - t0) / 1000)); };
  requestAnimationFrame(f); })"""


def wait_server():
    for _ in range(60):
        try:
            if urllib.request.urlopen(f"{URL}/_stcore/health").read() == b"ok":
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("server did not start")


def open_page(pg, path, width):
    pg.set_viewport_size({"width": width, "height": 900})
    pg.goto(URL + path)
    pg.wait_for_selector(".st-key-page", timeout=60000)
    if path != "/":
        pg.wait_for_selector(".js-plotly-plot", timeout=60000)
    pg.wait_for_timeout(2500)


def full_shot(pg, name, width):
    h = pg.evaluate("() => Math.max(...[...document.querySelectorAll('*')].map(e => e.scrollHeight))")
    pg.set_viewport_size({"width": width, "height": min(int(h) + 50, 12000)})
    pg.wait_for_timeout(1500)
    pg.screenshot(path=str(LOGS / "screens" / name))
    pg.set_viewport_size({"width": width, "height": 900})


def main():
    (LOGS / "screens").mkdir(exist_ok=True)
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                               "--server.port", str(PORT)], cwd=WEB, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    res = {"layout": {}, "focus": {}, "A7": {}, "A8": {}}
    try:
        wait_server()
        with sync_playwright() as p:
            br = p.chromium.launch(channel="chrome")
            pg = br.new_page()
            for name, path in PAGES.items():
                for w in WIDTHS:
                    open_page(pg, path, w)
                    res["layout"][f"{name}@{w}"] = pg.evaluate(MEASURE)
                    full_shot(pg, f"{name}_{w}.png", w)
                # D8: Tab through the first controls at 1440
                open_page(pg, path, 1440)
                steps = []
                for i in range(12):
                    pg.keyboard.press("Tab")
                    pg.wait_for_timeout(150)
                    steps.append(pg.evaluate(FOCUS))
                    if i == 3:
                        pg.screenshot(path=str(LOGS / "screens" / f"{name}_focus.png"))
                res["focus"][name] = steps
            # A7: no autoplay, step without Play, Play stops at the end (no loop) - FIFO tab at 1440
            open_page(pg, "/schedulers", 1440)
            a0 = pg.evaluate(CURRENT)
            pg.wait_for_timeout(4000)
            a1 = pg.evaluate(CURRENT)
            pg.locator(".st-key-caption_fifo").inner_text()
            cap0 = pg.locator(".st-key-caption_fifo").inner_text()
            pg.get_by_role("button", name="Next").first.click()
            pg.wait_for_timeout(3000)
            cap1, a2 = pg.locator(".st-key-caption_fifo").inner_text(), pg.evaluate(CURRENT)
            pg.get_by_role("button", name="Previous").first.click()
            pg.wait_for_timeout(3000)
            cap2 = pg.locator(".st-key-caption_fifo").inner_text()
            res["A7"] = {"slider_at_load": a0, "slider_after_4s": a1, "caption_changed_on_next": cap1 != cap0,
                         "slider_after_next": a2, "caption_back_on_previous": cap2 == cap0}
            br.close()
            # A8: frame rate during Play in a visible Chrome window (the laptop's real screen)
            br = p.chromium.launch(channel="chrome", headless=False)
            pg = br.new_page()
            open_page(pg, "/schedulers", 1440)
            idle = pg.evaluate(FPS)
            pg.locator(".js-plotly-plot .updatemenu-button").first.click()
            playing = pg.evaluate(FPS)
            pg.wait_for_timeout(15000)
            end1 = pg.evaluate(CURRENT)
            pg.wait_for_timeout(3000)
            end2 = pg.evaluate(CURRENT)
            res["A8"] = {"fps_idle": round(idle, 1), "fps_during_play": round(playing, 1)}
            res["A7"].update(slider_after_play=end1, slider_3s_later=end2)
            br.close()
    finally:
        server.terminate()
        server.wait(timeout=20)
    (LOGS / "browser_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
