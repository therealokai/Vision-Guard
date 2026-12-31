"""End-to-end browser test of the React web UI (docker compose up first; UI on :8080).

Drives a real Chrome: upload FAIL / PASS / REFER boards, wrong reviewer token refused, feedback recorded,
report download, History / Monitoring / About pages, all three themes. Fails on any browser console error or
API server error.
Run: python scripts/e2e_web.py [--url http://localhost:8080] [--shots DIR]
"""
import argparse
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

BOARDS = [("data/raw/VisA/pcb1/Data/Images/Anomaly/000.JPG", "FAIL"),
          ("data/raw/VisA/pcb1/Data/Images/Normal/0000.JPG", "PASS"),
          ("data/raw/VisA/pcb1/Data/Images/Normal/0208.JPG", "REFER")]


def main(url, shots):
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - 1))
    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        pg = b.new_page(viewport={"width": 1440, "height": 1000})
        # the deliberate wrong-token check makes the browser log one expected 403
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "status of 403" not in m.text else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(url)
        pg.get_by_text("Model robust_v1").wait_for(timeout=30000)
        prev_id = ""
        for img, want in BOARDS:
            pg.get_by_test_id("file-input").set_input_files(img)
            pg.get_by_test_id("file-name").filter(has_text=Path(img).name).wait_for()
            pg.get_by_role("button", name="Run inspection").click()
            pg.wait_for_function("p => { const e = document.querySelector('[data-testid=image-id]'); return e && e.textContent !== p; }",
                                 arg=prev_id, timeout=60000)
            prev_id = pg.get_by_test_id("image-id").inner_text()
            verdict = pg.get_by_test_id("verdict").locator(".verdict-word").inner_text()
            score = pg.get_by_test_id("score").inner_text()
            print(f"{img}: {verdict} (score {score})")
            assert verdict == want, f"expected {want}, got {verdict}"
            if shots:
                pg.wait_for_timeout(700)  # let the result animation finish
                pg.screenshot(path=f"{shots}/inspect_{want}.png", full_page=True)
        pg.get_by_label("Reviewer token").fill("wrong-token")
        pg.get_by_role("button", name="Confirm defective").click()
        pg.get_by_text("Not recorded (403)").wait_for(timeout=15000); print("wrong token: refused")
        pg.get_by_label("Reviewer token").fill("demo-token")
        pg.get_by_role("button", name="Confirm normal").click()
        pg.get_by_test_id("recorded").wait_for(timeout=15000); print("feedback:", pg.get_by_test_id("recorded").inner_text())
        with pg.expect_download() as d:
            pg.get_by_role("link", name="Download report").click()
        assert "VisionGuard" in Path(d.value.path()).read_text(encoding="utf-8"); print("report download: ok")
        # Models page: comparison tables list every model; "Use in Inspect" selects it
        pg.get_by_role("button", name="Models").click()
        pg.get_by_test_id("compare-table").wait_for(timeout=20000)
        n = pg.get_by_test_id("compare-table").locator("tbody tr").count()
        assert n == pg.get_by_test_id("resources-table").locator("tbody tr").count() >= 7, n
        print(f"Models: ok ({n} models compared)")
        if shots:
            pg.wait_for_timeout(900)
            pg.screenshot(path=f"{shots}/models.png", full_page=True)
        pg.get_by_test_id("use-svm_v1").click()
        pg.get_by_test_id("model-desc").wait_for(timeout=20000)
        assert pg.locator("#model").input_value() == "svm_v1"
        # every selectable model inspects the defective board and the result names that model
        for v in pg.locator("#model option").evaluate_all("os => os.map(o => o.value)"):
            pg.locator("#model").select_option(v)
            pg.get_by_test_id("file-input").set_input_files(BOARDS[0][0])
            pg.get_by_role("button", name="Run inspection").click()
            pg.wait_for_function("p => { const e = document.querySelector('[data-testid=image-id]'); return e && e.textContent !== p; }",
                                 arg=prev_id, timeout=120000)
            prev_id = pg.get_by_test_id("image-id").inner_text()
            verdict = pg.get_by_test_id("verdict").locator(".verdict-word").inner_text()
            assert pg.get_by_text(f"{v} · product pcb1").count(), v
            assert verdict == "FAIL", (v, verdict)
            print(f"  {v}: {verdict} (score {pg.get_by_test_id('score').inner_text()})")
        assert v == "svm_v1" and pg.get_by_text("No heatmap for this model").count(), "SVM result should say it has no heatmap"
        if shots:
            pg.wait_for_timeout(700)
            pg.screenshot(path=f"{shots}/inspect_svm.png", full_page=True)
        for nav, marker in (("History", "Audit log"), ("Monitoring", "Verdict distribution"), ("About & team", "Omar Khaled Sayed")):
            pg.get_by_role("button", name=nav).click()
            pg.get_by_text(marker).first.wait_for(timeout=20000)
            print(f"{nav}: ok")
            if shots:
                pg.wait_for_timeout(700)
                pg.screenshot(path=f"{shots}/{nav.split()[0].lower()}.png", full_page=True)
        assert pg.get_by_text("202680157").count() and pg.get_by_text("p-a.abouzaid37@zewailcity.edu.eg").count()
        for theme in ("Dark", "Light", "Blue"):
            pg.get_by_role("radio", name=theme).click()
            assert pg.evaluate("document.documentElement.dataset.theme") == theme.lower()
            if shots:
                pg.get_by_role("button", name="Inspect", exact=True).click(); pg.wait_for_timeout(400)
                pg.screenshot(path=f"{shots}/theme_{theme.lower()}.png", full_page=True)
        pg.reload(); assert pg.evaluate("document.documentElement.dataset.theme") == "blue"; print("themes: ok (persisted)")
        pg.set_viewport_size({"width": 390, "height": 844}); pg.wait_for_timeout(300)
        if shots:
            pg.screenshot(path=f"{shots}/mobile.png", full_page=True)
        b.close()
    log = subprocess.run(["docker", "compose", "logs", "--since", since, "api", "web"], capture_output=True, text=True).stdout
    server = [l for l in log.splitlines() if "Traceback" in l or " 500 " in l or "[error]" in l]
    assert not errors, "browser console errors:\n" + "\n".join(errors)
    assert not server, "server errors:\n" + "\n".join(server[:20])
    print("E2E OK: no browser or server errors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--shots")
    a = ap.parse_args()
    if a.shots:
        Path(a.shots).mkdir(parents=True, exist_ok=True)
    main(a.url, a.shots)
