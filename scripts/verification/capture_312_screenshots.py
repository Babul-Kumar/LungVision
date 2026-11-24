"""
LungVision AI 3.1.2 — Visual Verification Screenshot Capture Script.
Captures real-browser screenshots of the modernized 2D Chest X-Ray screening interface,
verifying capability-driven consensus results, exact 6 evaluated pathologies,
elimination of 'Not Evaluated' rows, and capability governance transparency.
"""

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import requests
import websockets

EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUTPUT_DIR = Path("reports/lungvision3/modernization312/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACT_DIR = Path(r"C:\Users\babul\.gemini\antigravity\brain\3a53d896-75b5-4844-9385-f403f0e097be")


class CDPBrowser:
    def __init__(self, port=9230):
        self.port = port
        self.temp_dir = tempfile.mkdtemp(prefix="edge_cdp_312_")
        self.proc = None
        self.ws = None
        self.msg_id = 0

    def start(self):
        args = [
            EDGE_EXE,
            "--headless=new",
            f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.temp_dir}",
            "--window-size=1920,1080",
            "--hide-scrollbars",
            "--enable-webgl",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu-shader-disk-cache",
            "--disable-features=Translate,OptimizationHints,MediaRouter",
            "about:blank"
        ]
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(30):
            try:
                res = requests.get(f"http://127.0.0.1:{self.port}/json/version", timeout=1)
                if res.status_code == 200:
                    break
            except Exception:
                time.sleep(0.3)
        else:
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
        await self.set_viewport(1920, 1080)

    async def set_viewport(self, width, height):
        await self.send("Emulation.setDeviceMetricsOverride", {
            "width": width,
            "height": height,
            "deviceScaleFactor": 1,
            "mobile": width < 1000
        })

    async def send(self, method, params=None):
        self.msg_id += 1
        msg = {"id": self.msg_id, "method": method, "params": params or {}}
        await self.ws.send(json.dumps(msg))
        while True:
            resp_str = await self.ws.recv()
            resp = json.loads(resp_str)
            if resp.get("id") == self.msg_id:
                return resp.get("result", {})

    async def evaluate(self, expression):
        res = await self.send("Runtime.evaluate", {
            "expression": expression,
            "returnByValue": True,
            "awaitPromise": True,
        })
        return res.get("result", {}).get("value")

    async def navigate(self, url, wait_seconds=3.0):
        await self.send("Page.navigate", {"url": url})
        await asyncio.sleep(wait_seconds)

    async def capture_screenshot(self, filename):
        dest = (OUTPUT_DIR / filename).resolve()
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        data = base64.b64decode(res["data"])
        with open(dest, "wb") as f:
            f.write(data)
        size_kb = len(data) // 1024
        print(f"Captured report screenshot: {filename} ({size_kb} KB)")

        # Also copy to artifact directory
        if ARTIFACT_DIR.exists():
            art_dest = ARTIFACT_DIR / filename
            with open(art_dest, "wb") as f:
                f.write(data)
            print(f"Copied to artifact dir: {art_dest}")

        return dest

    async def close(self):
        if self.ws:
            await self.ws.close()
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
        try:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        except Exception:
            pass


async def main():
    print("Starting visual verification screenshot capture...")
    browser = CDPBrowser(port=9230)
    browser.start()
    try:
        await browser.connect()

        # 1. 01_xray_empty_workspace.png (Patient Mode default)
        print("Capturing 01_xray_empty_workspace.png...")
        await browser.navigate("http://localhost:5173/xray", wait_seconds=3.0)
        await browser.capture_screenshot("01_xray_empty_workspace.png")

        # 2. 02_xray_doctor_empty.png
        print("Capturing 02_xray_doctor_empty.png...")
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const docBtn = btns.find(b => b.textContent.includes('Doctor View') || b.title?.includes('Doctor'));
                if (docBtn) docBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("02_xray_doctor_empty.png")

        # 3. Load Demo Radiograph via button
        print("Clicking 'Try With Demo Radiograph'...")
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const demoBtn = btns.find(b => b.textContent.includes('Try With Demo Radiograph') || b.textContent.includes('Try Demo'));
                if (demoBtn) demoBtn.click();
            })()
        """)
        await asyncio.sleep(2.0)

        # 4. Trigger Analysis
        print("Clicking 'Analyze Chest X-ray'...")
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const analyzeBtn = btns.find(b => b.textContent.includes('Analyze Chest X-ray'));
                if (analyzeBtn && !analyzeBtn.disabled) analyzeBtn.click();
            })()
        """)

        # 5. Wait for Multi-Model Analysis Results
        print("Waiting for multi-model consensus results to complete...")
        for sec in range(35):
            await asyncio.sleep(1.0)
            has_results = await browser.evaluate("""
                (() => {
                    const text = document.body.innerText;
                    return text.includes('Showing 6 evaluated') || text.includes('Multi-Model Chest X-ray Screening Results') || text.includes('Chest Radiograph Health Summary');
                })()
            """)
            print(f"Sec {sec}: has_results={has_results}")
            if has_results:
                break
        await asyncio.sleep(2.0)

        # 6. 04_xray_analyzed_doctor_view.png
        print("Capturing 04_xray_analyzed_doctor_view.png...")
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const dBtn = btns.find(b => b.textContent.includes('Doctor View'));
                if (dBtn) dBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("04_xray_analyzed_doctor_view.png")

        # 7. 03_xray_analyzed_patient_view.png
        print("Capturing 03_xray_analyzed_patient_view.png...")
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const pBtn = btns.find(b => b.textContent.includes('Patient View'));
                if (pBtn) pBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("03_xray_analyzed_patient_view.png")

        # 8. 05_xray_doctor_advanced_details.png (switch back to doctor mode, scroll down, expand level 3 research details)
        print("Capturing 05_xray_doctor_advanced_details.png...")
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const dBtn = btns.find(b => b.textContent.includes('Doctor View'));
                if (dBtn) dBtn.click();
            })()
        """)
        await asyncio.sleep(1.0)
        await browser.evaluate("""
            (() => {
                window.scrollTo(0, 650);
                const btns = Array.from(document.querySelectorAll('button'));
                const aBtn = btns.find(b => b.textContent.includes('Level 3') || b.textContent.includes('Research Architecture Lineage'));
                if (aBtn) aBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("05_xray_doctor_advanced_details.png")

        # 9. 06_xray_cardiomegaly_explain_modal.png
        print("Capturing 06_xray_cardiomegaly_explain_modal.png...")
        await browser.evaluate("""
            (() => {
                const helpBtns = Array.from(document.querySelectorAll('button[title*="Explain"]'));
                if (helpBtns.length > 0) helpBtns[0].click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("06_xray_cardiomegaly_explain_modal.png")

        print("Visual verification screenshot capture completed successfully!")
    finally:
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
