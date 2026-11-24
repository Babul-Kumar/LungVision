"""
LungVision AI 3.1.2 — Clinical Prediction UX Visual Verification Script.
Connects to running Vite frontend (http://localhost:5173) and FastAPI backend (http://127.0.0.1:8000)
via Microsoft Edge CDP and captures all 12+ required screening workflow states on real radiographs.
"""

import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from PIL import Image
import requests
import websockets

EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUTPUT_DIR = Path("reports/lungvision3/modernization312/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path(r"C:\Users\babul\.gemini\antigravity\brain\3a53d896-75b5-4844-9385-f403f0e097be")

POS_IMAGE = str(Path("sample data/00000032_035.png").resolve())
NEG_IMAGE = str(Path("sample data/00000947_001.png").resolve())


class CDPBrowser:
    def __init__(self, port: int = 9231):
        self.port = port
        self.temp_dir = tempfile.mkdtemp(prefix="edge_cdp_312_ux_")
        self.proc = None
        self.ws = None
        self.msg_id = 0

    def start(self):
        args = [
            EDGE_EXE,
            "--headless=new",
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.temp_dir}",
            "--window-size=1600,1100",
            "--hide-scrollbars",
            "--enable-webgl",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu-shader-disk-cache",
            "--disable-features=Translate,OptimizationHints,MediaRouter",
            "about:blank",
        ]
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(40):
            try:
                res = requests.get(f"http://127.0.0.1:{self.port}/json/version", timeout=1)
                if res.status_code == 200:
                    return
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("Failed to start Edge with CDP")

    async def connect(self):
        tabs = requests.get(f"http://127.0.0.1:{self.port}/json", timeout=2).json()
        page_tabs = [t for t in tabs if t.get("type") == "page"]
        if not page_tabs:
            raise RuntimeError("No page tab found")
        ws_url = page_tabs[0]["webSocketDebuggerUrl"]
        self.ws = await websockets.connect(ws_url, max_size=50 * 1024 * 1024)
        await self.send("Page.enable")
        await self.send("Runtime.enable")
        await self.send("DOM.enable")
        await self.set_viewport(1600, 1100)

    async def set_viewport(self, width: int, height: int):
        await self.send(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": 1,
                "mobile": width < 1000,
            },
        )

    async def send(self, method: str, params=None):
        self.msg_id += 1
        msg = {"id": self.msg_id, "method": method, "params": params or {}}
        await self.ws.send(json.dumps(msg))
        while True:
            resp_str = await self.ws.recv()
            resp = json.loads(resp_str)
            if resp.get("id") == self.msg_id:
                return resp.get("result", {})

    async def evaluate(self, expression: str):
        res = await self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
            },
        )
        return res.get("result", {}).get("value")

    async def wait_for_selector(self, selector: str, timeout_sec: float = 20.0):
        for _ in range(int(timeout_sec * 4)):
            found = await self.evaluate(f"Boolean(document.querySelector({json.dumps(selector)}))")
            if found:
                return True
            await asyncio.sleep(0.25)
        raise TimeoutError(f"Timed out waiting for selector: {selector}")

    async def navigate(self, url: str, wait_selector: str = '[data-testid="xray-file-input"]', wait_seconds: float = 0.6):
        await self.send("Page.navigate", {"url": url})
        await self.wait_for_selector(wait_selector, timeout_sec=25.0)
        await asyncio.sleep(wait_seconds)

    async def upload_file(self, file_path: str):
        await self.wait_for_selector('[data-testid="xray-file-input"]', timeout_sec=15.0)
        doc = await self.send("DOM.getDocument", {"depth": -1})
        root_id = doc["root"]["nodeId"]
        node = await self.send(
            "DOM.querySelector",
            {"nodeId": root_id, "selector": '[data-testid="xray-file-input"]'},
        )
        await self.send(
            "DOM.setFileInputFiles",
            {"nodeId": node["nodeId"], "files": [file_path]},
        )
        target_name = Path(file_path).name
        for _ in range(20):
            ready = await self.evaluate(
                f"document.body.innerText.includes({json.dumps(target_name)})"
            )
            if ready:
                break
            await asyncio.sleep(0.25)
        await asyncio.sleep(0.6)

    async def click_analyze_and_wait(self, timeout_sec: int = 35):
        await self.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const btn = btns.find(b => b.textContent && b.textContent.includes('Analyze Chest X-ray'));
                if (btn && !btn.disabled) btn.click();
            })()
            """
        )
        for _ in range(timeout_sec * 2):
            await asyncio.sleep(0.5)
            done = await self.evaluate(
                "Boolean(document.querySelector('[data-testid=\"overall-screening-card\"]'))"
            )
            if done:
                await asyncio.sleep(0.8)
                return True
        raise TimeoutError("Timed out waiting for screening results card")

    async def capture_screenshot(self, filename: str, full_page: bool = False):
        dest = (OUTPUT_DIR / filename).resolve()
        params = {"format": "png"}
        if full_page:
            full_height = await self.evaluate(
                """
                (() => {
                    const style = document.createElement('style');
                    style.id = '__cdp_fullpage_unlock';
                    style.textContent = `
                        html, body, #root, #root > div, #root > div > div, #root main {
                            height: auto !important;
                            min-height: 0 !important;
                            max-height: none !important;
                            overflow: visible !important;
                        }
                    `;
                    document.head.appendChild(style);
                    return Math.min(6000, Math.max(1100, Math.ceil(document.documentElement.scrollHeight)));
                })()
                """
            )
            await self.set_viewport(1600, int(full_height or 1100))
            await asyncio.sleep(0.35)
            params["captureBeyondViewport"] = True
        try:
            res = await self.send("Page.captureScreenshot", params)
        finally:
            if full_page:
                await self.evaluate(
                    """
                    (() => {
                        const s = document.getElementById('__cdp_fullpage_unlock');
                        if (s) s.remove();
                    })()
                    """
                )
                await self.set_viewport(1600, 1100)
                await asyncio.sleep(0.15)
        data = base64.b64decode(res["data"])
        with open(dest, "wb") as f:
            f.write(data)
        print(f"Captured {filename} ({len(data) // 1024} KB)")
        if ARTIFACT_DIR.exists():
            with open(ARTIFACT_DIR / filename, "wb") as f:
                f.write(data)
        return dest

    async def close(self):
        if self.ws:
            await self.ws.close()
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
        shutil.rmtree(self.temp_dir, ignore_errors=True)


async def main():
    blank_path = Path(tempfile.gettempdir()) / "lv_blank_inconclusive.png"
    img = Image.new("L", (256, 256), color=128)
    img.save(blank_path, format="PNG")

    browser = CDPBrowser(port=9231)
    browser.start()
    try:
        await browser.connect()

        # 1. Empty State (Patient View default)
        await browser.navigate("http://localhost:5173/xray?view=patient", wait_seconds=1.0)
        await browser.capture_screenshot("01_xray_empty_state.png")

        # 2. Upload Preview (with real image loaded)
        await browser.upload_file(POS_IMAGE)
        await browser.capture_screenshot("02_upload_preview.png")

        # 3. Processing State cleanly via ?loading=true&step=3 simulation on loaded sample
        await browser.navigate("http://localhost:5173/xray?view=doctor&sample=true&loading=true&step=3", wait_selector="h1", wait_seconds=1.5)
        await browser.capture_screenshot("03_processing_state.png")

        # 4, 7, 8, 9, 10, 11, 12: Analyze real positive disease radiograph (00000032_035.png - NIH Cardiomegaly 2/3 etc.)
        await browser.navigate("http://localhost:5173/xray?view=doctor", wait_seconds=0.8)
        await browser.upload_file(POS_IMAGE)
        # Configure NIH image source so disease-specific NIH thresholds apply accurately
        await browser.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const advBtn = btns.find(b => b.textContent && b.textContent.includes('Advanced Model & Inference Details'));
                if (advBtn) advBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.4)
        await browser.evaluate(
            """
            (() => {
                const selects = Array.from(document.querySelectorAll('select'));
                if (selects[0]) {
                    const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set;
                    setter.call(selects[0], 'nih_chestxray14');
                    selects[0].dispatchEvent(new Event('change', { bubbles: true }));
                }
            })()
            """
        )
        await asyncio.sleep(0.3)
        # Re-collapse left sidebar accordion before analyzing
        await browser.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const advBtn = btns.find(b => b.textContent && b.textContent.includes('Advanced Model & Inference Details'));
                if (advBtn) advBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.2)
        await browser.click_analyze_and_wait()

        # 4 & 7: Overall Abnormal Result & Positive Findings Collapsed
        await browser.evaluate("window.scrollTo(0, 0)")
        await asyncio.sleep(0.4)
        await browser.capture_screenshot("04_overall_abnormal_result.png")
        await browser.capture_screenshot("07_positive_findings_collapsed.png", full_page=True)
        await browser.capture_screenshot("11_doctor_mode.png", full_page=True)

        # 10: Patient Mode on same analyzed result
        await browser.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const pBtn = btns.find(b => b.title === 'Switch to Patient View');
                if (pBtn) pBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.5)
        await browser.capture_screenshot("10_patient_mode.png", full_page=True)

        # 8: Click Load More Details ↓ -> Positive Findings Expanded
        await browser.evaluate(
            """
            (() => {
                const btn = document.querySelector('[data-testid="load-more-details-btn"]');
                if (btn) btn.click();
            })()
            """
        )
        await asyncio.sleep(0.6)
        await browser.capture_screenshot("08_positive_findings_expanded.png", full_page=True)

        # 9: Switch back to Doctor Mode & expand Advanced Model Analysis
        await browser.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const dBtn = btns.find(b => b.title === 'Switch to Doctor / Clinician View');
                if (dBtn) dBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.4)
        await browser.evaluate(
            """
            (() => {
                const tog = document.querySelector('[data-testid="advanced-analysis-toggle"]');
                if (tog) tog.click();
            })()
            """
        )
        await asyncio.sleep(0.8)
        await browser.capture_screenshot("09_advanced_model_analysis.png", full_page=True)

        # 12: Printable Report Preview Modal (Doctor View with Technical Appendix)
        await browser.evaluate(
            """
            (() => {
                window.scrollTo(0, 0);
                const btns = Array.from(document.querySelectorAll('button'));
                const prevBtn = btns.find(b => b.textContent && b.textContent.includes('Report Preview'));
                if (prevBtn) prevBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.6)
        await browser.capture_screenshot("12_printable_report.png")
        # Close modal
        await browser.evaluate(
            """
            (() => {
                const closeBtn = document.querySelector('button[aria-label="Close Report Preview"]');
                if (closeBtn) closeBtn.click();
            })()
            """
        )

        # 5: Overall Negative Result (00000947_001.png under NIH source)
        await browser.navigate("http://localhost:5173/xray?view=patient", wait_seconds=0.8)
        await browser.upload_file(NEG_IMAGE)
        await browser.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const dBtn = btns.find(b => b.title === 'Switch to Doctor / Clinician View');
                if (dBtn) dBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.3)
        await browser.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const advBtn = btns.find(b => b.textContent && b.textContent.includes('Advanced Model & Inference Details'));
                if (advBtn) advBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.3)
        await browser.evaluate(
            """
            (() => {
                const selects = Array.from(document.querySelectorAll('select'));
                if (selects[0]) {
                    const setter = Object.getOwnPropertyDescriptor(window.HTMLSelectElement.prototype, 'value').set;
                    setter.call(selects[0], 'nih_chestxray14');
                    selects[0].dispatchEvent(new Event('change', { bubbles: true }));
                }
            })()
            """
        )
        await asyncio.sleep(0.2)
        await browser.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const pBtn = btns.find(b => b.title === 'Switch to Patient View');
                if (pBtn) pBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.2)
        await browser.click_analyze_and_wait()
        await browser.capture_screenshot("05_overall_negative_result.png")

        # 6: Inconclusive Result (Blank 256x256 image rejected by Quality Gate -> Inconclusive state)
        await browser.upload_file(str(blank_path))
        await browser.click_analyze_and_wait()
        await browser.capture_screenshot("06_inconclusive_result.png")

        # 13: Bonus — Demo sample (sample_frontal.png): Binary Abnormal signal without disease-specific match
        await browser.navigate(
            "http://localhost:5173/xray?view=patient&sample=true",
            wait_selector='[data-testid="xray-file-input"]',
            wait_seconds=1.2,
        )
        for _ in range(20):
            has_demo = await browser.evaluate("document.body.innerText.includes('demo_frontal_chest_xray.png')")
            if has_demo:
                break
            await asyncio.sleep(0.25)
        await browser.click_analyze_and_wait(timeout_sec=45)
        await browser.capture_screenshot("13_binary_abnormal_no_disease_match.png")

        # Verify History save & reopen flow on live app (non-demo study)
        await browser.navigate("http://localhost:5173/history", wait_selector="h1", wait_seconds=1.2)
        history_has_study = await browser.evaluate(
            "document.body.innerText.includes('00000032_035.png') && document.body.innerText.includes('00000947_001.png')"
        )
        clicked = await browser.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const openBtn = btns.find(b => b.textContent && /(open|restore|load|view study|reopen|inspect)/i.test(b.textContent));
                if (openBtn) {
                    openBtn.click();
                    return openBtn.textContent.trim();
                }
                return btns.map(b => (b.textContent || '').trim()).filter(Boolean).join(' | ');
            })()
            """
        )
        await browser.wait_for_selector('[data-testid="overall-screening-card"]', timeout_sec=15.0)
        restored_ok = await browser.evaluate(
            "document.body.innerText.includes('Chest X-ray Analysis')"
        )
        print(f"History reopen live check: history_has_study={history_has_study}, clicked={clicked}, restored_ok={restored_ok}")

        print("All 13 clinical UX screenshots captured successfully!")
    finally:
        if blank_path.exists():
            blank_path.unlink()
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
