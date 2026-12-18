"""Run against a local dev server with an empty test account and SESSIONID in the environment."""
import argparse
import base64
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser()
parser.add_argument("destination", type=Path)
parser.add_argument("--baseline", type=Path)
args = parser.parse_args()
args.destination.mkdir(parents=True, exist_ok=True)
origin = "http://127.0.0.1:8000"
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=os.getenv("CHROMIUM", "/usr/bin/chromium"))
    page = browser.new_page()
    page.context.add_cookies([dict(name="sessionid", value=os.environ["SESSIONID"], url=origin)])
    for route in ["", "research", "dashboard", "upload", "history"]:
        url = origin + "/" + (route + "/" if route else "")
        assert page.goto(url).ok and page.url == url
        name = (route or "home") + ".png"
        shot = page.screenshot(path=args.destination/name, animations="disabled", full_page=True)
        if args.baseline and route not in {"dashboard", "upload"}:
            assert shot == (args.baseline/name).read_bytes(), name
    if args.baseline:
        page.goto(origin + "/upload/")
        # Local canvas fixture. This uploads to the test account.
        data = page.evaluate("""() => {
          const c = document.createElement('canvas');
          c.width = c.height = 80;
          return c.toDataURL().split(',')[1];
        }""")
        page.locator("input[type=file]").set_input_files(
            dict(name="sample.png", mimeType="image/png", buffer=base64.b64decode(data)))
        page.wait_for_function("document.querySelector('#preview img').naturalWidth === 80")
        assert not page.locator("#preview video").is_visible()
        page.click("#analyse-btn")
        page.wait_for_url("**/analysis/*/")
        page.get_by_text("Download forensic PDF").wait_for()
        assert page.locator('img[alt="Uploaded image"]').is_visible()
        with page.expect_download() as download:
            page.get_by_text("Download forensic PDF").click()
        assert download.value.path().read_bytes().startswith(b"%PDF-")
    browser.close()
