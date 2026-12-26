"""End-to-end browser test of the running dashboard (docker compose up first).

Drives a real Chrome: upload -> inspect -> reviewer feedback -> report download -> History / Monitoring / About.
Fails if any step is missing or the dashboard container logs a server error during the run.
Run: python scripts/e2e_dashboard.py [image ...]   (needs playwright + Chrome)
"""
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

URL = "http://localhost:8501"
IMGS = sys.argv[1:] or ["data/raw/VisA/pcb1/Data/Images/Anomaly/000.JPG", "data/raw/VisA/pcb1/Data/Images/Normal/0000.JPG",
        "data/raw/VisA/pcb1/Data/Images/Normal/0208.JPG"]  # FAIL, PASS, REFER (validation boards)


def server_errors(since):
    log = subprocess.run(["docker", "compose", "logs", "--since", since, "dashboard"], capture_output=True, text=True).stdout
    return [l for l in log.splitlines() if "Error" in l or "Traceback" in l or "Exception" in l]


def main():
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - 1))
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True)
        pg = b.new_page()
        pg.goto(URL); pg.get_by_text("Inspect a board").wait_for(timeout=30000)
        for img in IMGS:
            pg.locator("input[type=file]").set_input_files(img)
            pg.get_by_text(img.rsplit("/", 1)[-1], exact=True).first.wait_for(timeout=30000)
            line = pg.locator("p").filter(has_text="· ID")
            prev = line.first.inner_text() if line.count() else ""
            pg.get_by_role("button", name="Run inspection").click()
            # wait for a NEW result line (new image ID), not the previous board's still-rendered verdict
            pg.wait_for_function("p => [...document.querySelectorAll('p')].some(e => e.innerText.includes('· ID') && e.innerText !== p)",
                                 arg=prev, timeout=60000)
            score = pg.get_by_test_id("stMetricValue").first.inner_text()
            pg.wait_for_selector("img[src*='media'], [data-testid=stImage] img", timeout=30000)
            verdict = pg.locator("h2").filter(has_text="PASS").or_(pg.locator("h2").filter(has_text="FAIL")).or_(
                pg.locator("h2").filter(has_text="REFER")).first.inner_text()
            print(f"{img}: {verdict.strip()} (score {score})")
        pg.get_by_label("Reviewer token (for overrides)").fill("wrong-token"); pg.keyboard.press("Enter")
        pg.get_by_role("button", name="Confirm DEFECTIVE").click()
        pg.get_by_text("Not recorded (403)").wait_for(timeout=30000); print("wrong token: refused")
        pg.get_by_label("Reviewer token (for overrides)").fill("demo-token"); pg.keyboard.press("Enter")
        pg.get_by_role("button", name="Confirm DEFECTIVE").click()
        pg.get_by_text("Recorded by").wait_for(timeout=30000); print("feedback: recorded")
        with pg.expect_download() as d:
            pg.get_by_role("button", name="Download report (HTML)").click()
        assert "VisionGuard" in open(d.value.path(), encoding="utf-8").read(); print("report download: ok")
        for name, marker in (("History", "Audit log"), ("Monitoring", "Score drift (PSI)"), ("About", "Data attribution")):
            pg.get_by_text(name, exact=True).click(); pg.get_by_text(marker).first.wait_for(timeout=30000)
            print(f"{name} page: ok")
        assert not pg.locator("[data-testid=stException]").count(), "exception shown in the page"
        b.close()
    errs = server_errors(since)
    assert not errs, "dashboard server errors:\n" + "\n".join(errs[:20])
    print("E2E OK: no server errors")


if __name__ == "__main__":
    main()
