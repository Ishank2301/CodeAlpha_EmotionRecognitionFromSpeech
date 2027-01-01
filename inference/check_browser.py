"""Check synthetic audio transport through the live Speech Lab. Requires Playwright, Chrome and SPEECH_LAB_OWNER_KEY."""
import os
import wave
import struct
import random
from io import BytesIO

from playwright.sync_api import sync_playwright

url = "https://ishank-speech-lab.vercel.app"
token = os.environ["SPEECH_LAB_OWNER_KEY"]
buf = BytesIO()
rng = random.Random(19)
samples = tuple(rng.randint(-10000, 10000) for _ in range(66150))
with wave.open(buf, "wb") as f:
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(22050)
    f.writeframes(struct.pack("<66150h", *samples))

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page()
    page.set_default_timeout(90000)
    for width in (390, 1366):
        page.set_viewport_size({"width": width, "height": 950})
        assert page.goto(url).status == 200
        page.locator("#metrics tr").last.wait_for()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator("#key").fill(token)
        page.locator("#file").set_input_files({
            "name": "generated.wav", "mimeType": "audio/wav", "buffer": buf.getvalue()
        })
        with page.expect_response(url + "/api/predict") as result:
            page.locator("#submit").click()
        response = result.value
        body = response.request.post_data_buffer
        assert len(body) == 66150 * 4
        # Chromium normalizes positive and negative signed PCM extrema separately.
        expected = (n / (32767 if n > 0 else 32768) for n in samples)
        maximum = max(abs(a - b) for a, b in zip(struct.unpack("<66150f", body), expected))
        print(width, response.status, "maximum transport error", maximum, flush=True)
        assert maximum < 1e-6
        assert response.status == 200 and "no-store" in response.headers["cache-control"]
        page.locator("#scores tr").last.wait_for()
        assert page.locator("#scores tr").count() == 8
        assert abs(sum(response.json().values()) - 1) < .01
    browser.close()
