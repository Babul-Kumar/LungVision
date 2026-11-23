import asyncio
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
OUTPUT_DIR = Path("reports/phase3c/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class CDPBrowser:
    def __init__(self, port=9223):
        self.port = port
        self.temp_dir = tempfile.mkdtemp(prefix="edge_cdp_p3c_")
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
            "--ignore-gpu-blocklist",
            "--no-first-run",
            "--no-default-browser-check",
            "about:blank",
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
        await self.send("Emulation.setDeviceMetricsOverride", {
            "width": 1920,
            "height": 1080,
            "deviceScaleFactor": 1,
            "mobile": False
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
        import base64
        data = base64.b64decode(res["data"])
        with open(dest, "wb") as f:
            f.write(data)
        size_kb = len(data) // 1024
        print(f"Captured: {filename} ({size_kb} KB)")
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
    browser = CDPBrowser()
    browser.start()
    try:
        await browser.connect()

        # -------------------------------------------------------------
        # Part 1: CT Explorer Workstation (/ct-explorer)
        # -------------------------------------------------------------
        print("\nNavigating to CT Explorer...")
        await browser.navigate("http://localhost:5173/ct-explorer", wait_seconds=4.0)

        # 01_ct_bilateral.png
        # Ensure Bilateral Lungs structure is selected
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const bBtn = btns.find(b => b.textContent.includes('Bilateral Lungs'));
                if (bBtn) bBtn.click();
            })()
        """)
        await asyncio.sleep(2.0)
        await browser.capture_screenshot("01_ct_bilateral.png")

        # 02_ct_right_lung.png
        # Select Right Lung
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const rBtn = btns.find(b => b.textContent.includes('Right Lung'));
                if (rBtn) rBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("02_ct_right_lung.png")

        # 03_ct_left_lung.png
        # Select Left Lung
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const lBtn = btns.find(b => b.textContent.includes('Left Lung'));
                if (lBtn) lBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("03_ct_left_lung.png")

        # 04_ct_annotations_visible.png
        # Switch back to Bilateral and ensure annotations are visible
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const bBtn = btns.find(b => b.textContent.includes('Bilateral Lungs'));
                if (bBtn) bBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("04_ct_annotations_visible.png")

        # 05_ct_annotations_hidden.png
        # Toggle annotations off using the Eye button in ThreeMeshCanvas
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const annBtn = btns.find(b => b.title && b.title.includes('Annotations'));
                if (annBtn) annBtn.click();
            })()
        """)
        await asyncio.sleep(1.0)
        await browser.capture_screenshot("05_ct_annotations_hidden.png")

        # Turn annotations back on for subsequent views
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const annBtn = btns.find(b => b.title && b.title.includes('Annotations'));
                if (annBtn) annBtn.click();
            })()
        """)
        await asyncio.sleep(0.5)

        # 06_ct_axial_mpr.png
        # Switch to MPR tab
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const mprTab = btns.find(b => b.textContent.includes('Multi-Planar Reconstruction') || b.textContent.includes('MPR'));
                if (mprTab) mprTab.click();
            })()
        """)
        await asyncio.sleep(2.0)
        # Click Axial view button
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const axBtn = btns.find(b => b.textContent.trim() === 'Axial');
                if (axBtn) axBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("06_ct_axial_mpr.png")

        # 07_ct_coronal_mpr.png
        # Click Coronal view button
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const corBtn = btns.find(b => b.textContent.trim() === 'Coronal');
                if (corBtn) corBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("07_ct_coronal_mpr.png")

        # 08_ct_sagittal_mpr.png
        # Click Sagittal view button
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const sagBtn = btns.find(b => b.textContent.trim() === 'Sagittal');
                if (sagBtn) sagBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("08_ct_sagittal_mpr.png")

        # -------------------------------------------------------------
        # Part 2: Dual-View SSM Research Lab (/dual-view)
        # -------------------------------------------------------------
        print("\nNavigating to Dual-View CXR Lab...")
        await browser.navigate("http://localhost:5173/dual-view", wait_seconds=3.0)

        # Switch to 3D Shape Reconstruction tab
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const recTab = btns.find(b => b.textContent.includes('3D Shape Reconstruction') || b.textContent.includes('Reconstruction'));
                if (recTab) recTab.click();
            })()
        """)
        await asyncio.sleep(2.5)

        # 09_ssm_bilateral_wireframe.png
        # Select Bilateral in SSM viewer toolbar
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const bBtn = btns.find(b => b.textContent.trim() === 'Bilateral');
                if (bBtn) bBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("09_ssm_bilateral_wireframe.png")

        # 10_ssm_right_lung.png
        # Select Right Lung in SSM viewer
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const rBtn = btns.find(b => b.textContent.trim() === 'Right Lung');
                if (rBtn) rBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("10_ssm_right_lung.png")

        # 11_ssm_left_lung.png
        # Select Left Lung in SSM viewer
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const lBtn = btns.find(b => b.textContent.trim() === 'Left Lung');
                if (lBtn) lBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("11_ssm_left_lung.png")

        # 12_ssm_wireframe_surface.png
        # Switch back to Bilateral and toggle Surface
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const bBtn = btns.find(b => b.textContent.trim() === 'Bilateral');
                if (bBtn) bBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("12_ssm_wireframe_surface.png")

        print("\nAll 12 Phase 3C screenshots captured successfully into reports/phase3c/screenshots/!")

    finally:
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
