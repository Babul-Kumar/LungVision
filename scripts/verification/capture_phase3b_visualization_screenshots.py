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
OUTPUT_DIR = Path("reports/phase3/visualization-redesign")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

class CDPBrowser:
    def __init__(self, port=9222):
        self.port = port
        self.temp_dir = tempfile.mkdtemp(prefix="edge_cdp_")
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
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

async def run_capture():
    browser = CDPBrowser()
    browser.start()
    try:
        await browser.connect()
        print("Connected to Headless Edge via CDP.")

        # 1. Dual-View CXR Lab - Initial Workspace
        print("\n[1/12] Dual-View CXR Lab: Initial Workspace...")
        await browser.navigate("http://localhost:5173/dual-view", wait_seconds=3.5)
        await browser.capture_screenshot("01_ssm_lab_initial_workspace.png")

        # 2. Dual-View CXR Lab - Frontal and Lateral Radiographs
        print("\n[2/12] Dual-View CXR Lab: Loading Paired Radiographs...")
        # Click the button with load demo bi-planar radiograph
        load_btn_clicked = await browser.evaluate("""
            (() => {
                const buttons = Array.from(document.querySelectorAll('button'));
                const btn = buttons.find(b => b.title?.includes('demo bi-planar') || b.textContent?.includes('Sample Pair') || b.textContent?.includes('Demo'));
                if (btn) { btn.click(); return true; }
                return false;
            })()
        """)
        print(f"  Load button clicked: {load_btn_clicked}")
        await asyncio.sleep(3.0)
        await browser.capture_screenshot("02_ssm_lab_frontal_lateral_radiographs.png")

        # 3. Dual-View CXR Lab - Wireframe Reconstruction
        print("\n[3/12] Dual-View CXR Lab: Triggering 3D Reconstruction...")
        reconstruct_clicked = await browser.evaluate("""
            (() => {
                const buttons = Array.from(document.querySelectorAll('button'));
                const btn = buttons.find(b => b.textContent?.includes('Reconstruct 3D') || b.textContent?.includes('Reconstruction') || b.title?.includes('Reconstruct'));
                if (btn) { btn.click(); return true; }
                return false;
            })()
        """)
        print(f"  Reconstruct button clicked: {reconstruct_clicked}")
        await asyncio.sleep(4.5)
        await browser.capture_screenshot("03_ssm_lab_wireframe_reconstruction.png")

        # 4. Dual-View CXR Lab - Translucent Surface
        print("\n[4/12] Dual-View CXR Lab: Showing Translucent Surface...")
        # Toggle surface or adjust wireframe to emphasize translucent research model
        await browser.evaluate("""
            (() => {
                const buttons = Array.from(document.querySelectorAll('button'));
                const wireframeBtn = buttons.find(b => b.title?.includes('Toggle Wireframe Mesh Edges') || b.textContent?.includes('Wireframe'));
                // Click to highlight translucent surface alone or toggle
                if (wireframeBtn) { wireframeBtn.click(); return true; }
                return false;
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("04_ssm_lab_translucent_surface.png")
        # Toggle wireframe back on
        await browser.evaluate("""
            (() => {
                const buttons = Array.from(document.querySelectorAll('button'));
                const wireframeBtn = buttons.find(b => b.title?.includes('Toggle Wireframe Mesh Edges') || b.textContent?.includes('Wireframe'));
                if (wireframeBtn) { wireframeBtn.click(); return true; }
                return false;
            })()
        """)
        await asyncio.sleep(0.5)

        # 5. Dual-View CXR Lab - Shape Parameters
        print("\n[5/12] Dual-View CXR Lab: Exposing Shape Parameters Drawer...")
        drawer_opened = await browser.evaluate("""
            (() => {
                const buttons = Array.from(document.querySelectorAll('button'));
                const drawerBtn = buttons.find(b => b.title?.includes('Visual Parameters') || b.title?.includes('Parameters Drawer'));
                if (drawerBtn) { drawerBtn.click(); return true; }
                return false;
            })()
        """)
        print(f"  Drawer button clicked: {drawer_opened}")
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("05_ssm_lab_shape_parameters.png")

        # 6. CT Explorer - Solid Bilateral Reconstruction
        print("\n[6/12] CT Explorer: Solid Bilateral Reconstruction...")
        await browser.navigate("http://localhost:5173/ct-explorer?tab=3d", wait_seconds=5.0)
        # Ensure Bilateral Lungs is active
        await browser.evaluate("""
            (() => {
                const buttons = Array.from(document.querySelectorAll('button'));
                const btn = buttons.find(b => b.textContent?.trim() === 'Bilateral Lungs');
                if (btn) { btn.click(); return true; }
                return false;
            })()
        """)
        await asyncio.sleep(2.0)
        await browser.capture_screenshot("06_ct_explorer_solid_bilateral.png")

        # 7. CT Explorer - Right Lung Selection
        print("\n[7/12] CT Explorer: Right Lung Selection...")
        await browser.evaluate("""
            (() => {
                const buttons = Array.from(document.querySelectorAll('button'));
                const btn = buttons.find(b => b.textContent?.trim() === 'Right Lung');
                if (btn) { btn.click(); return true; }
                return false;
            })()
        """)
        await asyncio.sleep(2.0)
        await browser.capture_screenshot("07_ct_explorer_right_lung.png")

        # 8. CT Explorer - Left Lung Selection
        print("\n[8/12] CT Explorer: Left Lung Selection...")
        await browser.evaluate("""
            (() => {
                const buttons = Array.from(document.querySelectorAll('button'));
                const btn = buttons.find(b => b.textContent?.trim() === 'Left Lung');
                if (btn) { btn.click(); return true; }
                return false;
            })()
        """)
        await asyncio.sleep(2.0)
        await browser.capture_screenshot("08_ct_explorer_left_lung.png")

        # 9. CT Explorer - Volumetry Panel
        print("\n[9/12] CT Explorer: Volumetry Panel...")
        # Switch back to Bilateral Lungs and scroll down to view Volumetry and Topology Audit
        await browser.evaluate("""
            (() => {
                const buttons = Array.from(document.querySelectorAll('button'));
                const btn = buttons.find(b => b.textContent?.trim() === 'Bilateral Lungs');
                if (btn) { btn.click(); }
                window.scrollTo({ top: 350, behavior: 'instant' });
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("09_ct_explorer_volumetry_panel.png")

        # 10. CT Explorer - Axial MPR
        print("\n[10/12] CT Explorer: Axial MPR...")
        await browser.navigate("http://localhost:5173/ct-explorer?tab=mpr&view=axial", wait_seconds=4.0)
        await browser.evaluate("""
            (() => {
                window.scrollTo({ top: 0, behavior: 'instant' });
            })()
        """)
        await asyncio.sleep(1.0)
        await browser.capture_screenshot("10_ct_explorer_axial_mpr.png")

        # 11. CT Explorer - Coronal MPR
        print("\n[11/12] CT Explorer: Coronal MPR...")
        await browser.navigate("http://localhost:5173/ct-explorer?tab=mpr&view=coronal", wait_seconds=3.0)
        await browser.capture_screenshot("11_ct_explorer_coronal_mpr.png")

        # 12. CT Explorer - Sagittal MPR
        print("\n[12/12] CT Explorer: Sagittal MPR...")
        await browser.navigate("http://localhost:5173/ct-explorer?tab=mpr&view=sagittal", wait_seconds=3.0)
        await browser.capture_screenshot("12_ct_explorer_sagittal_mpr.png")

        print("\nAll 12 screenshots successfully captured into reports/phase3/visualization-redesign/!")
    finally:
        await browser.close()

if __name__ == "__main__":
    asyncio.run(run_capture())
