"""End-to-end check of the extension's content script in a real Chrome (no extension install).

    uv run python -I demo/e2e.py [--headed] [--shots DIR]
    uv run python -I demo/e2e.py --live      # the live https://cse.snu.ac.kr site
    uv run python -I demo/e2e.py --musinsa   # live Musinsa search -> product page

Starts the MindReader server on 127.0.0.1 with the saved cse.snu.ac.kr pages
(data/raw/web/cse_snu) served by path. It then opens them in the system Chrome through
Playwright and injects demo/extension/content.js. The script's server calls go straight to the
local server (window.__mindreaderApi) instead of through the extension's background worker.

The scenario: hover over three professors' e-mails, and check that the panel promotes e-mail
for every professor and outlines the e-mail cells. Then open a detail page, look at its
research section, go back to the list, fetch the detail pages, and check that research areas
appear in the panel.

`--live` runs the same scenario on the live site, which is a React single-page app. Detail pages
open by clicking a professor's name, a client-side navigation that the script must notice.
The script's server calls are routed by Playwright to the Flask app in-process
(/__mindreader/*), and the page's CSP is bypassed, as it is for a real content script.
"""

import argparse
import logging
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

from mindreader.board.session import load_model

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script directory
from server import create_app

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "raw" / "web" / "cse_snu"
PORT = 8766
SHIM = """window.__mindreaderApi = (path, body) => fetch(path, {method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({...body, session: "e2e"})}).then(r => r.json());"""


def panel(page) -> dict:
    return page.evaluate("""() => {
      const s = document.getElementById('mindreader-host').shadowRoot;
      return {status: s.querySelector('.st').textContent,
              preds: [...s.querySelectorAll('.pr')].map(r => r.innerText.replace(/\\s+/g, ' ')),
              heads: [...s.querySelectorAll('.sec h4')].map(h => h.textContent),
              rows: [...s.querySelectorAll('.sec')].map(x => x.querySelectorAll('.row').length),
              fetch: !!s.querySelector('[data-act=fetch]'),
              outlined: [...document.querySelectorAll('[data-mr-id]')]
                 .filter(e => e.style.outline.includes('solid')).length};
    }""")


def inline(page) -> dict:
    """What the script changed in the page itself."""
    return page.evaluate("""() => ({
      lines: document.querySelectorAll('[data-mr-ui]').length,
      sample: [...document.querySelectorAll('[data-mr-ui]')].slice(0, 2).map(n => n.innerText),
      dimmed: [...document.querySelectorAll('[data-mr-id]')].filter(e => e.style.opacity === '0.4').length,
      sum: document.getElementById('mindreader-host').shadowRoot.querySelector('.sum').textContent})""")


def load(page, path):
    page.goto(f"http://127.0.0.1:{PORT}{path}")
    page.add_script_tag(path=str(ROOT / "demo" / "extension" / "content.js"))
    page.wait_for_function("() => { const h = document.getElementById('mindreader-host');"
                           " return h && h.shadowRoot.querySelector('.st').textContent"
                           ".startsWith('보드'); }", timeout=15000)


def hover(page, selector, n=0):
    page.locator(selector).nth(n).hover()
    page.wait_for_timeout(1400)  # > DWELL_MS


LIVE_SHIM = SHIM.replace("fetch(path,", "fetch('/__mindreader' + path,")


def run_live(args, model, check):
    client = create_app(model, None, log_dir=None).test_client()

    def handle(route):
        path = route.request.url.split("/__mindreader", 1)[1]
        r = client.post(path, data=route.request.post_data, content_type="application/json")
        route.fulfill(status=r.status_code, body=r.data, content_type="application/json")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=not args.headed)
        ctx = browser.new_context(viewport={"width": 1280, "height": 900}, bypass_csp=True)
        ctx.route("**/__mindreader/**", handle)
        page = ctx.new_page()
        page.add_init_script(LIVE_SHIM)
        base = "https://cse.snu.ac.kr"
        page.goto(base + "/ko/people/faculty", wait_until="networkidle")
        page.add_script_tag(path=str(ROOT / "demo" / "extension" / "content.js"))
        page.wait_for_function("() => { const h = document.getElementById('mindreader-host');"
                               " return h && h.shadowRoot.querySelector('.st').textContent"
                               ".startsWith('보드'); }", timeout=20000)
        p = panel(page)
        print("  live list page:", p["status"])
        check(p["status"].startswith("보드: 목록 4"), "live faculty page -> a faculty board")
        for i in range(3):
            hover(page, "a[href^='mailto:']", i)
        p = panel(page)
        print("  after 3 e-mail hovers:", p["preds"][:3], "outlined", p["outlined"])
        check(p["preds"][0].startswith("이메일"), "live: top prediction is e-mail")
        check(p["outlined"] >= 40, "live: e-mail cells outlined")
        q = inline(page)
        print("  in page:", {k: q[k] for k in ("dimmed", "sum")})
        check(q["dimmed"] >= 40, "live: the cards' other fields are dimmed")
        if args.shots:
            args.shots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(args.shots / "live_list_email.png"))
        # client-side navigation to a detail page
        page.locator("a[href='/ko/people/faculty/1']").nth(1).click()
        page.wait_for_function("() => document.getElementById('mindreader-host').shadowRoot"
                               ".querySelector('.st').textContent.startsWith('보드: 상세')",
                               timeout=20000)
        p = panel(page)
        print("  live detail page (SPA navigation):", p["status"])
        check("상세" in p["status"], "live: SPA navigation re-scans the detail page")
        hover(page, "text=딥러닝, 기계 학습")
        page.go_back()
        page.wait_for_function("() => document.getElementById('mindreader-host').shadowRoot"
                               ".querySelector('.st').textContent.startsWith('보드: 목록')",
                               timeout=20000)
        p = panel(page)
        print("  back on the list:", p["preds"][:3], p["heads"])
        check("연구 분야 — 모든 항목" in p["heads"], "live: research promoted after the detail look")
        if True:  # no click: the script fetches the detail pages by itself
            page.wait_for_function("() => document.querySelectorAll('[data-mr-ui]').length >= 30",
                                   timeout=90000)
            page.wait_for_timeout(1500)
            rows = page.evaluate(r"""() => [...document.getElementById('mindreader-host')
              .shadowRoot.querySelectorAll('.row')].map(r => r.innerText.replace(/\s+/g,' '))""")
            n_res = len([r for r in rows if r and "—" not in r])
            print(f"  research rows after fetching detail pages: {n_res}; e.g. {rows[1:3]}")
            check(n_res >= 30, "live: research areas fetched for most professors")
            q = inline(page)
            print("  in page:", q["lines"], "lines;", q["sample"][:1])
            check(q["lines"] >= 30, "live: a research line inserted under each professor's name")
            # looking at an inserted line counts as looking at that cell
            before = page.evaluate("() => document.getElementById('mindreader-host').shadowRoot"
                                   ".querySelector('.sec h4').textContent")
            page.locator("[data-mr-ui]").nth(2).hover()
            page.wait_for_timeout(1400)
            after = page.evaluate("() => document.getElementById('mindreader-host').shadowRoot"
                                  ".querySelector('.sec h4').textContent")
            check(before != after, f"live: hovering an inserted line is a look ({before} -> {after})")
            # every value is shown in full, multi-valued fields as one bullet per value
            full = page.evaluate("""() => [...document.querySelectorAll('[data-mr-ui]')].map(n => ({
                cut: n.scrollHeight > n.clientHeight + 1, bullets: n.querySelectorAll('li').length}))""")
            check(not any(f["cut"] for f in full), "live: no inserted block is cut off")
            # links: promote the homepage (fetched with the same detail pages) and click-check
            links = page.evaluate("""() => { window.__mindreaderDebug().promote('url');
                const as = [...document.querySelectorAll('[data-mr-ui] a')];
                return {n: as.length, ok: as.filter(a => /^https?:/.test(a.href)
                        && a.target === '_blank' && a.rel.includes('noopener')).length,
                        sample: as.slice(0, 2).map(a => a.href)}; }""")
            print("  homepage links:", links)
            check(links["n"] >= 20 and links["ok"] == links["n"],
                  "live: homepages are links that open in a new tab")
            check(sum(f["bullets"] >= 2 for f in full) >= 20,
                  f"live: research areas shown as bullets ({sum(f['bullets'] >= 2 for f in full)} "
                  f"blocks with >= 2 bullets)")
            if args.shots:
                page.locator("[data-mr-ui]").nth(5).scroll_into_view_if_needed()
                page.wait_for_timeout(500)
                page.screenshot(path=str(args.shots / "live_inline_lines.png"))
        if args.shots:
            page.screenshot(path=str(args.shots / "live_list_research.png"))
        browser.close()


def inject(page):
    page.add_script_tag(path=str(ROOT / "demo" / "extension" / "content.js"))
    page.wait_for_function("() => { const h = document.getElementById('mindreader-host');"
                           " return h && h.shadowRoot.querySelector('.st').textContent"
                           ".startsWith('보드'); }", timeout=30000)


def run_musinsa(args, model, check):
    """Live Musinsa: look at three prices in a search grid, then open one product's page."""
    import re

    client = create_app(model, None, log_dir=None).test_client()

    def handle(route):
        path = route.request.url.split("/__mindreader", 1)[1]
        r = client.post(path, data=route.request.post_data, content_type="application/json")
        route.fulfill(status=r.status_code, body=r.data, content_type="application/json")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=not args.headed)
        ctx = browser.new_context(viewport={"width": 1366, "height": 900}, bypass_csp=True,
                                  locale="ko-KR")
        ctx.route("**/__mindreader/**", handle)
        page = ctx.new_page()
        page.add_init_script(LIVE_SHIM)
        page.goto("https://www.musinsa.com/search/goods?keyword=%ED%9B%84%EB%93%9C%ED%8B%B0",
                  wait_until="domcontentloaded")
        page.wait_for_timeout(4000)
        inject(page)
        print("  musinsa search, first render:", panel(page)["status"])
        for _ in range(3):  # the grid renders more rows as the user scrolls; the script rescans
            page.mouse.wheel(0, 2500)
            page.wait_for_timeout(1200)
        page.wait_for_timeout(2500)
        page.mouse.wheel(0, -20000)
        page.wait_for_timeout(800)
        p = panel(page)
        print("  musinsa search, after scrolling:", p["status"])
        check(re.search(r"목록 (\d+)×", p["status"]) and
              int(re.search(r"목록 (\d+)×", p["status"]).group(1)) >= 30,
              "musinsa: the product grid is one board of >= 30 items")
        dbg = page.evaluate("""() => { const d = window.__mindreaderDebug();
          const b = d.boards.find(x => x.kind === 'list');
          const keys = b.items.map(i => i.key);
          return {n: keys.length, uniq: new Set(keys).size, sample: keys.slice(0, 3),
                  gone: b.items.filter(i => i.gone).length}; }""")
        print("  board items:", dbg)
        check(dbg["n"] == dbg["uniq"], "musinsa: no duplicate items after rescans")
        prices = page.get_by_text(re.compile(r"^[\d,]+원$"))
        for i in range(3):
            prices.nth(i).hover()
            page.wait_for_timeout(1400)
        p = panel(page)
        print("  after 3 price hovers:", p["preds"][:3], "rows", max(p["rows"] or [0]),
              "outlined", p["outlined"])
        check(p["preds"][0].startswith("가격"), "musinsa: top prediction is price")
        check(max(p["rows"] or [0]) >= 30, "musinsa: price promoted for every product")
        check(max(p["rows"] or [0]) <= dbg["n"], "musinsa: promoted rows are the grid's items")
        check(p["outlined"] >= 20, "musinsa: rendered price cells outlined")
        q = inline(page)
        print("  in page:", {k: q[k] for k in ("dimmed", "sum")})
        check(q["dimmed"] >= 20, "musinsa: other fields of the rendered cards dimmed")
        if args.shots:
            args.shots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(args.shots / "musinsa_price.png"))
        link = page.locator("a[href*='/products/']").first
        href = link.get_attribute("href")
        page.goto(href if href.startswith("http") else "https://www.musinsa.com" + href,
                  wait_until="domcontentloaded")
        page.wait_for_timeout(4000)
        inject(page)  # a real content script is injected by Chrome on every page load
        p = panel(page)
        print("  product page:", p["status"])
        check("상세" in p["status"], "musinsa: the product page has a profile")
        if args.shots:
            page.screenshot(path=str(args.shots / "musinsa_product.png"))
        browser.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--shots", type=Path)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--musinsa", action="store_true")
    args = ap.parse_args()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    model = load_model()
    model.name = "M3"
    fails = []

    def check(cond, msg):
        print(("  ok   " if cond else "  FAIL ") + msg)
        if not cond:
            fails.append(msg)

    if args.live or args.musinsa:
        (run_musinsa if args.musinsa else run_live)(args, model, check)
        print(f"{'PASS' if not fails else 'FAIL'}: {len(fails)} failures")
        raise SystemExit(1 if fails else 0)
    srv = make_server("127.0.0.1", PORT, create_app(model, SNAP, log_dir=None), threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=not args.headed)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.add_init_script(SHIM)
            page.on("pageerror", lambda e: fails.append(f"page error: {e}"))

            load(page, "/ko/people/faculty")
            p = panel(page)
            print("  list page:", p["status"])
            check(p["status"] == "보드: 목록 44×6, 목록 4×4", "faculty page -> 44x6 and 4x4 boards")
            # sweep the pointer across many cells without resting: nothing should count
            box = page.locator("a[href^='mailto:']").nth(0).bounding_box()
            page.mouse.move(box["x"] + 5, box["y"] + 3)
            page.mouse.move(box["x"] + 5, box["y"] + 1500, steps=40)  # ~40 events, fast
            page.wait_for_timeout(1300)
            n_obs = page.evaluate("() => document.getElementById('mindreader-host').shadowRoot"
                                  ".querySelector('.sec h4')?.textContent || ''")
            check("관찰 0회" in n_obs or n_obs == "", f"passing over cells is not a look ({n_obs!r})")
            for i in range(3):
                hover(page, "a[href^='mailto:']", i)
            p = panel(page)
            print("  after 3 e-mail hovers:", p["preds"][:3])
            check(p["preds"][0].startswith("이메일"), "top prediction is e-mail")
            check("이메일 — 모든 항목" in p["heads"], "panel promotes e-mail for every item")
            check(max(p["rows"]) == 44, f"promoted e-mail rows = 44 (got {max(p['rows'])})")
            check(p["outlined"] == 44, f"44 e-mail cells outlined (got {p['outlined']})")
            q = inline(page)
            print("  in page:", q)
            check(q["dimmed"] >= 44 and q["sum"].startswith("이메일 강조 중"),
                  "in page: other fields dimmed in every card, header says e-mail")
            if args.shots:
                args.shots.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(args.shots / "list_email.png"))

            load(page, "/ko/people/faculty/1")
            p = panel(page)
            print("  detail page:", p["status"])
            check(p["status"] == "보드: 상세 1×7", "detail page -> one profile with 7 attributes")
            hover(page, "text=딥러닝, 기계 학습")
            p = panel(page)
            print("  after research hover:", p["preds"][:3])

            load(page, "/ko/people/faculty")
            hover(page, "text=그래프/텐서 분석", 0) if page.locator("text=그래프/텐서 분석").count() else None
            p = panel(page)
            print("  back on list:", p["preds"][:3], p["heads"])
            has_research = "연구 분야 — 모든 항목" in p["heads"]
            check(has_research, "research is promoted after the detail-page look")
            if has_research and p["fetch"]:
                page.evaluate("() => document.getElementById('mindreader-host').shadowRoot"
                              ".querySelector('[data-act=fetch]').click()")
                page.wait_for_timeout(4000)
                rows = page.evaluate("""() => [...document.getElementById('mindreader-host')
                  .shadowRoot.querySelectorAll('.row')].map(r => r.innerText.replace(/\\s+/g,' '))""")
                research = [r for r in rows if "딥러닝" in r]
                print("  research rows:", research[:2])
                check(bool(research), "fetched research areas appear for the saved detail page")
                check(not panel(page)["fetch"], "fetch button is gone once every page was tried")
                q = inline(page)
                print("  in page:", q)
                check(q["lines"] >= 1 and "딥러닝" in " ".join(q["sample"]),
                      "in page: a research line under the fetched professor's name")
            if args.shots:
                page.screenshot(path=str(args.shots / "list_research.png"))
            browser.close()
    finally:
        srv.shutdown()
    print(f"{'PASS' if not fails else 'FAIL'}: {len(fails)} failures")
    for f in fails:
        print("   ", f)
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
