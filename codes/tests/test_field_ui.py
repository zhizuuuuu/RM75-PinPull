"""Optional Playwright rehearsal. Run with python -m tests.test_field_ui.

Uses demo mode and temporary files. No production database, device or remote service.
"""
import csv
from http.server import ThreadingHTTPServer
import io
import json
import os
import tempfile
import threading

from pinexp.field.__main__ import handler
from pinexp.field.store import Ledger


def check(browser, url, width):
    page = browser.new_page(viewport={"width": width, "height": 890}, accept_downloads=True)
    page.set_default_timeout(5000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.wait_for_selector("#firstTrial")

    def fill(**data):
        for key, value in data.items():
            page.fill(f'[name="{key}"]', value)

    def select(**data):
        for key, value in data.items():
            page.select_option(f'[name="{key}"]', value)

    def pick(name, value):
        radio = page.locator(f'input[name="{name}"][value="{value}"]')
        page.locator("label.choice").filter(has=radio).click()

    def layout():
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

    fill(operator="本人", batch="B1", site="S1", criterion="模拟判据")
    layout()
    page.click("#firstTrial")
    assert page.is_checked('[name="target"][value="pull_out_lu"]')
    assert page.is_checked('[name="skill"][value="pi05"]')
    select(initial="approach")
    page.click(".cta")
    page.wait_for_selector("#copy")
    episode = page.inner_text(".metadata strong")
    assert episode.startswith("SIM_")
    page.reload()
    page.wait_for_selector("#copy")
    assert episode == page.inner_text(".metadata strong")
    pick("outcome", "unknown")
    pick("assistance", "no")
    assert "腕部" in page.inner_text("#explain")
    assert page.locator('[name="phone"], option[value="self_phone"]').count() == 0
    assert page.input_value('[name="review_source"]') == ""
    select(failure="unknown", review_source="self_wrist")
    fill(elapsed_s="1:70")
    page.click(".cta")
    assert page.evaluate("document.activeElement.name") == "elapsed_s"
    fill(elapsed_s="1:39.5", log_ref=f"raw/{episode}/run/")
    page.click("#process summary")
    select(grasped="yes", detached="yes", dropped="unknown")
    fill(time_origin="第一条请求", contact_s="1：03", detached_s="99", hold_s="3")
    layout()
    page.click(".cta")
    page.wait_for_selector("#formError:not([hidden])")
    assert "连续持有" in page.inner_text("#formError")
    fill(detached_s="93")
    assert "持续持有至第 96 秒" in page.inner_text("#timingPreview")
    assert "首次接触至结束 36.5 秒" in page.inner_text("#timingPreview")
    page.click(".cta")
    page.click("[data-edit]")
    assert page.input_value('[name="contact_s"]') == "63"
    assert page.input_value('[name="review_source"]') == "self_wrist"
    fill(hold_s="", reason="模拟复核")
    page.click(".cta")
    page.locator("[data-view]").filter(has_text="v3").wait_for()
    page.click("[data-view]")
    assert "本人复看腕部相机录像" in page.inner_text("#history")
    layout()
    page.click("#close")
    files = {}
    for ext in ("csv", "json"):
        with page.expect_download() as out:
            page.click(f'a[href="/records.{ext}"]')
        files[ext] = out.value.path().read_text(encoding="utf-8-sig")
    row = next(csv.DictReader(io.StringIO(files["csv"])))
    assert row["phone"] == "" and row["review_source"] == "self_wrist"
    assert row["elapsed_s"] == "99.5" and row["hold_s"] == ""
    revisions = json.loads(files["json"])["revisions"]
    assert revisions[1]["hold_s"] == 3 and revisions[2]["hold_s"] is None
    assert not errors, errors
    page.close()


def main():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("PINEXP_BROWSER"), args=["--disable-gpu"])
        for width in (360, 768, 1366):
            with tempfile.TemporaryDirectory() as root:
                ledger = Ledger(root, "demo")
                with ThreadingHTTPServer(("127.0.0.1", 0), handler(ledger)) as server:
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    try:
                        check(browser, f"http://127.0.0.1:{server.server_port}/", width)
                    finally:
                        server.shutdown()
                        thread.join()
            print(width, "px: registration, reload, seconds, conflict, edit, CSV and JSON passed")
        browser.close()


if __name__ == "__main__":
    main()
