"""Optional real-browser acceptance test. Run directly from the repository root."""
import argparse
from io import BytesIO
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check_browser(url, chromium, screenshot):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chromium, args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1440, "height": 1080}, device_scale_factor=1)
        page.set_default_timeout(25000)
        page_errors = []
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.goto(url)
        page.get_by_role("heading", name="Account overview").wait_for()
        page.locator(".js-plotly-plot").nth(1).wait_for()
        if screenshot:
            page.screenshot(path=screenshot, animations="disabled")
        sidebar = page.locator('[data-testid="stSidebar"]')
        with page.expect_download() as sample_export:
            sidebar.get_by_text("Download sample CSV", exact=True).click()
        raw = pd.read_csv(sample_export.value.path())
        assert len(raw) > 4000
        sidebar.get_by_text("Upload CSV", exact=True).click()
        upload = page.locator('input[type=file]')
        upload.set_input_files({"name": "bad.csv", "mimeType": "text/csv", "buffer": b"wrong\n123\n"})
        page.get_by_text("Missing required columns:", exact=False).wait_for()
        subset = raw[raw.account_id.eq("AC-101")].copy()
        subset["account_id"] = "UPLOAD-DEMO"
        subset.drop(columns="starting_equity", inplace=True)
        upload.set_input_files({"name": "example.csv", "mimeType": "text/csv",
                                "buffer": subset.to_csv(index=False).encode()})
        field = page.get_by_role("spinbutton")
        field.fill("500000")
        field.press("Enter")
        page.get_by_role("heading", name="Account overview").wait_for()
        page.get_by_text("−₹313.92", exact=True).wait_for()
        sidebar.get_by_text("Anomaly Detection", exact=True).click()
        page.get_by_text("Precision and recall require verified labels.", exact=False).wait_for()
        sidebar.get_by_text("Reports", exact=True).click()
        with page.expect_download() as report:
            page.get_by_text("Download report (.md)", exact=True).click()
        report_body = Path(report.value.path()).read_text(encoding="utf-8")
        assert "UPLOAD-DEMO" in report_body and "Educational alert" in report_body
        with page.expect_download() as ledger:
            page.get_by_text("Download daily ledger (.csv)", exact=True).click()
        exported = pd.read_csv(BytesIO(Path(ledger.value.path()).read_bytes()))
        assert len(exported) == 180 and exported.trades.sum() == len(subset)
        assert int(exported.forest_flag.notna().sum()) == 51
        assert not page_errors, page_errors
        browser.close()
        print("PASS: charts, sample download, invalid upload, valid upload, opening balance, "
              "unlabeled detection and both account exports.")


def run(chromium=None, screenshot=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py",
                                   "--server.headless=true", "--server.address=127.0.0.1",
                                   f"--server.port={port}"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                try:
                    if urlopen(url + "/_stcore/health", timeout=1).read() == b"ok":
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise RuntimeError("Streamlit did not become healthy.")
            check_browser(url, chromium, screenshot)
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", help="Optional path to an installed Chromium binary.")
    parser.add_argument("--screenshot", help="Optional path for the sample overview screenshot.")
    args = parser.parse_args()
    run(args.chromium, args.screenshot)
