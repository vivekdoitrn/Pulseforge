"""Optional browser check of the dashboard (needs `pip install playwright` and a Chromium build). Starts nothing: run the dashboard first.
It visits every page at desktop and phone width, clicks every radio option, tab, toggle and expander, follows every sidebar link, and reports
Streamlit exceptions, horizontal overflow and console errors. Usage: python stage6/dashboard/ui_check.py [--url http://localhost:8501] [--out report.json]"""
import argparse, json, sys, time
from playwright.sync_api import sync_playwright

PAGES = ["", "ai4i-models", "ai4i-failures", "ai4i-explainability", "ai4i-robustness", "nasa-data", "nasa-results", "about"]
VIEWPORTS = {"desktop": {"width": 1440, "height": 900}, "phone": {"width": 390, "height": 844}}

def exc(pg): return pg.locator("[data-testid=stException]").count()

def run(url, out):
    rep = {"url": url, "checks": [], "problems": []}
    with sync_playwright() as p:
        b = p.chromium.launch()
        for vname, vp in VIEWPORTS.items():
            ctx = b.new_context(viewport=vp, is_mobile=(vname == "phone"), has_touch=(vname == "phone")); pg = ctx.new_page(); console = []
            pg.on("console", lambda m: console.append(m.text) if m.type == "error" else None)
            for page in PAGES:
                pg.goto(f"{url}/{page}"); pg.wait_for_selector("[data-testid=stMain]", timeout=60000); time.sleep(3)
                n = {"radio": 0, "tab": 0, "toggle": 0, "expander": 0}
                def check(what):
                    time.sleep(1.0)
                    if exc(pg): rep["problems"].append(f"{vname} /{page}: exception after {what}")
                def interact(tag):
                    # only elements that are currently visible (content of inactive tabs is hidden until its tab is selected)
                    for gi in range(pg.locator("[role=radiogroup]").count()):
                        g = pg.locator("[role=radiogroup]").nth(gi)
                        if not g.is_visible(): continue
                        opts = g.locator("label[data-testid=stRadioOption]")
                        for oi in range(opts.count()):
                            try: opts.nth(oi).click(timeout=5000); n["radio"] += 1; check(f"{tag} radio {gi}.{oi}")
                            except Exception as e: rep["problems"].append(f"{vname} /{page}: {tag} radio {gi}.{oi} not clickable ({type(e).__name__})")
                    for ti in range(pg.locator("[data-testid=stCheckbox] label").count()):
                        t = pg.locator("[data-testid=stCheckbox] label").nth(ti)
                        if not t.is_visible(): continue
                        try: t.click(timeout=5000); n["toggle"] += 1; check(f"{tag} toggle {ti}"); t.click(timeout=5000)
                        except Exception as e: rep["problems"].append(f"{vname} /{page}: {tag} toggle {ti} ({type(e).__name__})")
                    for ei in range(pg.locator("[data-testid=stExpander] summary").count()):
                        x = pg.locator("[data-testid=stExpander] summary").nth(ei)
                        if not x.is_visible(): continue
                        try: x.click(timeout=5000); n["expander"] += 1; check(f"{tag} expander {ei}")
                        except Exception as e: rep["problems"].append(f"{vname} /{page}: {tag} expander {ei} ({type(e).__name__})")
                interact("base")
                for ti in range(pg.locator("[role=tab]").count()):
                    try: pg.locator("[role=tab]").nth(ti).click(timeout=5000); n["tab"] += 1; check(f"tab {ti}")
                    except Exception as e: rep["problems"].append(f"{vname} /{page}: tab {ti} not clickable ({type(e).__name__})"); continue
                    interact(f"tab{ti}")
                over = pg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                main_over = pg.evaluate("(()=>{const m=document.querySelector('[data-testid=stMain]');return m?m.scrollWidth-m.clientWidth:0})()")
                if over > 2 or main_over > 2: rep["problems"].append(f"{vname} /{page}: horizontal overflow {over}/{main_over}px")
                rep["checks"].append({"viewport": vname, "page": page or "overview", "interactions": n, "exceptions": exc(pg), "overflow_px": max(over, main_over)})
            # sidebar links
            pg.goto(f"{url}/"); pg.wait_for_selector("[data-testid=stMain]", timeout=60000); time.sleep(2)
            if vname == "phone":
                try: pg.locator("[data-testid=stExpandSidebarButton], [data-testid=stSidebarCollapsedControl] button").first.click(timeout=5000); time.sleep(1)
                except Exception: pass
            links = pg.locator("[data-testid=stSidebarNav] a, [data-testid=stSidebarNavLink]"); total = links.count(); ok = 0
            for li in range(total):
                try:
                    if vname == "phone" and not pg.locator("[data-testid=stSidebarNavLink]").first.is_visible():
                        pg.locator("[data-testid=stExpandSidebarButton], [data-testid=stSidebarCollapsedControl] button").first.click(timeout=5000); time.sleep(1)
                    links.nth(li).click(timeout=5000); time.sleep(2); ok += 1
                    if exc(pg): rep["problems"].append(f"{vname}: exception after sidebar link {li}")
                except Exception as e: rep["problems"].append(f"{vname}: sidebar link {li} failed ({type(e).__name__})")
            rep["checks"].append({"viewport": vname, "sidebar_links": total, "followed": ok})
            errs = [c for c in console if "favicon" not in c.lower() and "404" not in c]   # the 404s are Streamlit probing /<page>/_stcore/health on deep links (harmless; the app works)
            if errs: rep["problems"].append(f"{vname}: console errors: {sorted(set(errs))[:3]}")
            ctx.close()
        b.close()
    tot = {k: sum(c.get("interactions", {}).get(k, 0) for c in rep["checks"]) for k in ("radio", "tab", "toggle", "expander")}; rep["interaction_totals"] = tot
    if min(tot.values()) == 0: rep["problems"].append(f"no interactions of some kind were exercised: {tot} (selectors out of date?)")
    rep["ok"] = not rep["problems"]; json.dump(rep, open(out, "w"), indent=1); print(json.dumps({"ok": rep["ok"], "interaction_totals": tot, "problems": rep["problems"], "n_checks": len(rep["checks"])}, indent=1)); return rep["ok"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://localhost:8501"); ap.add_argument("--out", default="ui_check_report.json"); a = ap.parse_args()
    sys.exit(0 if run(a.url.rstrip("/"), a.out) else 1)
