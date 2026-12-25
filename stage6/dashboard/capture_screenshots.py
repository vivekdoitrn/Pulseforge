"""Optional: capture screenshots of every page and key state (needs playwright + Chromium; run the dashboard first).
Usage: python stage6/dashboard/capture_screenshots.py OUT_DIR [--url http://localhost:8501] [--scale 2]"""
import argparse, time
from pathlib import Path
from playwright.sync_api import sync_playwright
# (file, url path, [clicks]) ; a click is the visible text of a radio option, tab or toggle
SHOTS = [("01_overview", "", []), ("02_ai4i_models_dev", "ai4i-models", []), ("03_ai4i_models_locked_history", "ai4i-models", ["Historical locked-set aggregates (Stage 5)"]),
         ("04_ai4i_failures_types", "ai4i-failures", []), ("05_ai4i_failures_twf", "ai4i-failures", ["Tool-wear failures (TWF)"]),
         ("06_ai4i_explain_rf_shap", "ai4i-explainability", []), ("07_ai4i_explain_detectors", "ai4i-explainability", ["Detectors · sensitivity"]), ("08_ai4i_explain_examples", "ai4i-explainability", ["Worked examples"]),
         ("09_ai4i_robust_sensors", "ai4i-robustness", []), ("10_ai4i_robust_shift", "ai4i-robustness", ["Changed operating conditions"]),
         ("11_nasa_data", "nasa-data", []), ("12_nasa_results_scores_0.3", "nasa-results", []), ("13_nasa_results_scores_0.2_rrcf", "nasa-results", ["0.2 mm  (sensitivity)"]),
         ("14_nasa_results_differences", "nasa-results", ["Are the differences real?"]), ("15_nasa_results_per_case", "nasa-results", ["Where the models succeed and fail"]),
         ("16_nasa_results_scatter", "nasa-results", ["Where the models succeed and fail", "Score against measured wear"]), ("17_about", "about", [])]
MOBILE = ["01_overview", "02_ai4i_models_dev", "05_ai4i_failures_twf", "07_ai4i_explain_detectors", "10_ai4i_robust_shift", "11_nasa_data", "12_nasa_results_scores_0.3", "17_about"]

def shoot(url, out, scale):
    out = Path(out); (out / "desktop").mkdir(parents=True, exist_ok=True); (out / "mobile").mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        for kind, vp in (("desktop", {"width": 1440, "height": 900}), ("mobile", {"width": 390, "height": 844})):
            ctx = b.new_context(viewport=vp, device_scale_factor=scale, is_mobile=(kind == "mobile"), has_touch=(kind == "mobile")); pg = ctx.new_page()
            for name, path, clicks in SHOTS:
                if kind == "mobile" and name not in MOBILE: continue
                pg.set_viewport_size(vp); pg.goto(f"{url}/{path}"); pg.wait_for_selector("[data-testid=stMain]", timeout=60000); time.sleep(4)
                for c in clicks:
                    pg.get_by_text(c, exact=True).first.click(); time.sleep(2.5)
                time.sleep(1); h = pg.evaluate("document.querySelector('[data-testid=stMain]').scrollHeight")
                pg.set_viewport_size({"width": vp["width"], "height": max(vp["height"], min(h + 40, 6000))}); time.sleep(2.5)
                pg.screenshot(path=str(out / kind / f"{name}.png")); print(kind, name, "exceptions:", pg.locator("[data-testid=stException]").count(), "height", h)
            ctx.close()
        b.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--url", default="http://localhost:8501"); ap.add_argument("--scale", type=float, default=2); a = ap.parse_args(); shoot(a.url.rstrip("/"), a.out, a.scale)
