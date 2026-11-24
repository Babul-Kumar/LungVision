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
OUTPUT_DIR = Path("reports/lungvision3/modernization311/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class CDPBrowser:
    def __init__(self, port=9225):
        self.port = port
        self.temp_dir = tempfile.mkdtemp(prefix="edge_cdp_311_")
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

        # =============================================================
        # GROUP 1: DASHBOARD VERIFICATION (Screenshots 01-06)
        # =============================================================
        print("\n--- GROUP 1: DASHBOARD VERIFICATION ---")

        # 01_dashboard_fresh_launch & 03_dashboard_empty_history
        await browser.navigate("http://localhost:5173/", wait_seconds=3.0)
        # Clear any history in storage to demonstrate fresh launch
        await browser.evaluate("""
            (() => {
                try {
                    localStorage.removeItem('lungvision_history');
                    sessionStorage.removeItem('lungvision_history');
                } catch(e) {}
            })()
        """)
        await browser.navigate("http://localhost:5173/", wait_seconds=2.0)
        await browser.capture_screenshot("01_dashboard_fresh_launch.png")
        await browser.capture_screenshot("03_dashboard_empty_history.png")

        # Seed realistic history into localStorage for 02_dashboard_with_history
        seed_history_js = """
            (() => {
                const mockHistory = [
                    {
                        id: 'hist-1',
                        timestamp: Date.now() - 3600000,
                        type: 'xray_multilabel',
                        filename: 'PATIENT_0042_PA.png',
                        patientId: 'PT-8842',
                        provenance: 'NEW_EXAMINATION',
                        status: 'COMPLETED',
                        resultSummary: 'Consensus Engine (5 models): Cardiomegaly & Infiltration Detected',
                        data: {}
                    },
                    {
                        id: 'hist-2',
                        timestamp: Date.now() - 7200000,
                        type: 'ct_session',
                        filename: 'LIDC-IDRI-0002_CT_Volume.nii.gz',
                        patientId: 'LIDC-IDRI-0002',
                        provenance: 'NEW_EXAMINATION',
                        status: 'COMPLETED',
                        resultSummary: '3D CT Volume Analyzed: Bilateral Lungs (3,412 mL), Watertight Cardiac Mesh',
                        data: {}
                    },
                    {
                        id: 'hist-3',
                        timestamp: Date.now() - 14400000,
                        type: 'dual_view_ssm',
                        filename: 'CXR_PA_098.png + CXR_LL_098.png',
                        patientId: 'SSM-CHEST-98',
                        provenance: 'NEW_EXAMINATION',
                        status: 'COMPLETED',
                        resultSummary: '3D SSM Surface Reconstructed: 3,380.4 mL (R: 1,842.1 mL, L: 1,538.3 mL)',
                        data: {
                            volumetry: {
                                total_lung_volume_ml: 3380.4,
                                right_lung_ml: 1842.1,
                                left_lung_ml: 1538.3,
                                symmetry_ratio: 1.20,
                                cardiac_volume_ml: 685.2,
                                cardiothoracic_ratio: 0.44
                            }
                        }
                    }
                ];
                try {
                    localStorage.setItem('lungvision_history', JSON.stringify(mockHistory));
                    sessionStorage.setItem('lungvision_history', JSON.stringify(mockHistory));
                } catch(e) {}
            })()
        """
        await browser.evaluate(seed_history_js)
        await browser.navigate("http://localhost:5173/", wait_seconds=2.0)
        await browser.capture_screenshot("02_dashboard_with_history.png")

        # 04_dashboard_sidebar_expanded
        await browser.capture_screenshot("04_dashboard_sidebar_expanded.png")

        # 05_dashboard_sidebar_collapsed
        await browser.evaluate("""
            (() => {
                const collapseBtn = document.querySelector('button[title*="Collapse"], button[title*="Toggle Sidebar"], aside button');
                if (collapseBtn) collapseBtn.click();
            })()
        """)
        await asyncio.sleep(1.0)
        await browser.capture_screenshot("05_dashboard_sidebar_collapsed.png")

        # Re-expand sidebar
        await browser.evaluate("""
            (() => {
                const expandBtn = document.querySelector('button[title*="Expand"], aside button');
                if (expandBtn) expandBtn.click();
            })()
        """)
        await asyncio.sleep(0.5)

        # 06_dashboard_mobile_view
        await browser.set_viewport(768, 1024)
        await browser.navigate("http://localhost:5173/", wait_seconds=2.0)
        await browser.capture_screenshot("06_dashboard_mobile_view.png")
        await browser.set_viewport(1920, 1080)

        # =============================================================
        # GROUP 2: 2D CHEST X-RAY SCREENING (Screenshots 07-14)
        # =============================================================
        print("\n--- GROUP 2: 2D CHEST X-RAY SCREENING ---")

        # 07_xray_empty_dropzone
        await browser.navigate("http://localhost:5173/xray", wait_seconds=2.5)
        await browser.capture_screenshot("07_xray_empty_dropzone.png")

        # 08_xray_file_selected (Sample loaded)
        await browser.navigate("http://localhost:5173/xray?sample=true", wait_seconds=2.5)
        await browser.capture_screenshot("08_xray_file_selected.png")

        # 09_xray_upload_progress
        await browser.navigate("http://localhost:5173/xray?sample=true&loading=true&step=2", wait_seconds=2.0)
        await browser.capture_screenshot("09_xray_upload_progress.png")

        # 10_xray_processing_milestones
        await browser.navigate("http://localhost:5173/xray?sample=true&loading=true&step=3", wait_seconds=2.0)
        await browser.capture_screenshot("10_xray_processing_milestones.png")

        # 11_xray_consensus_results
        await browser.navigate("http://localhost:5173/xray?sample=true&analyze=true", wait_seconds=6.0)
        await browser.capture_screenshot("11_xray_consensus_results.png")

        # 12_xray_patient_mode
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const pBtn = btns.find(b => b.textContent.includes('Patient View'));
                if (pBtn) pBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("12_xray_patient_mode.png")

        # 13_xray_doctor_mode
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const dBtn = btns.find(b => b.textContent.includes('Doctor View'));
                if (dBtn) dBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("13_xray_doctor_mode.png")

        # 14_xray_advanced_details
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const aBtn = btns.find(b => b.textContent.includes('Advanced Model') || b.textContent.includes('Technical Details'));
                if (aBtn) aBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("14_xray_advanced_details.png")

        # =============================================================
        # GROUP 3: 3D CT VOLUMETRIC EXPLORER (Screenshots 15-27)
        # =============================================================
        print("\n--- GROUP 3: 3D CT VOLUMETRIC EXPLORER ---")

        # 15_ct_empty_workspace
        await browser.navigate("http://localhost:5173/ct-explorer", wait_seconds=2.5)
        await browser.capture_screenshot("15_ct_empty_workspace.png")

        # 16_ct_upload_progress
        await browser.navigate("http://localhost:5173/ct-explorer?loading=true", wait_seconds=2.0)
        await browser.capture_screenshot("16_ct_upload_progress.png")

        # Load CT Demo
        await browser.navigate("http://localhost:5173/ct-explorer?demo=true", wait_seconds=4.0)

        # 17_ct_bilateral_lungs
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const bBtn = btns.find(b => b.textContent.includes('Bilateral Lungs'));
                if (bBtn) bBtn.click();
            })()
        """)
        await asyncio.sleep(2.0)
        await browser.capture_screenshot("17_ct_bilateral_lungs.png")

        # 18_ct_right_lung_only
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const btn = btns.find(b => b.textContent.trim() === 'Right Lung' || b.textContent.includes('Right Lung Only'));
                if (btn) btn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("18_ct_right_lung_only.png")

        # 19_ct_left_lung_only
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const btn = btns.find(b => b.textContent.trim() === 'Left Lung' || b.textContent.includes('Left Lung Only'));
                if (btn) btn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("19_ct_left_lung_only.png")

        # 20_ct_heart_only
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const btn = btns.find(b => b.textContent.includes('Heart') || b.textContent.includes('Cardiac'));
                if (btn) btn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("20_ct_heart_only.png")

        # 21_ct_airways_only
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const btn = btns.find(b => b.textContent.includes('Airways') || b.textContent.includes('Tracheobronchial'));
                if (btn) btn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("21_ct_airways_only.png")

        # 22_ct_all_organs
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const btn = btns.find(b => b.textContent.includes('All Organs') || b.textContent.includes('Multi-Organ'));
                if (btn) btn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("22_ct_all_organs.png")

        # Switch to Tab 2: MPR Slice Viewer
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const mprTab = btns.find(b => b.textContent.includes('MPR') || b.textContent.includes('Multi-Planar'));
                if (mprTab) mprTab.click();
            })()
        """)
        await asyncio.sleep(2.0)

        # 23_ct_mpr_axial
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const axBtn = btns.find(b => b.textContent.includes('Axial'));
                if (axBtn) axBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("23_ct_mpr_axial.png")

        # 24_ct_mpr_coronal
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const corBtn = btns.find(b => b.textContent.includes('Coronal'));
                if (corBtn) corBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("24_ct_mpr_coronal.png")

        # 25_ct_mpr_sagittal
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const sagBtn = btns.find(b => b.textContent.includes('Sagittal'));
                if (sagBtn) sagBtn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("25_ct_mpr_sagittal.png")

        # 26_ct_analysis_details
        # Switch back to 3D tab and expand details
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const tab1 = btns.find(b => b.textContent.includes('3D') && b.textContent.includes('Surface'));
                if (tab1) tab1.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const dBtn = btns.find(b => b.textContent.includes('Analysis Details') || b.textContent.includes('Technical Telemetry'));
                if (dBtn) dBtn.click();
            })()
        """)
        await asyncio.sleep(1.0)
        await browser.capture_screenshot("26_ct_analysis_details.png")

        # 27_ct_drr_synthesis
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const drrTab = btns.find(b => b.textContent.includes('DRR') || b.textContent.includes('Digitally Reconstructed'));
                if (drrTab) drrTab.click();
            })()
        """)
        await asyncio.sleep(2.0)
        await browser.capture_screenshot("27_ct_drr_synthesis.png")

        # =============================================================
        # GROUP 4: DUAL-VIEW CXR 3D SSM LAB (Screenshots 28-34)
        # =============================================================
        print("\n--- GROUP 4: DUAL-VIEW CXR 3D SSM LAB ---")

        # 28_ssm_empty_workspace
        await browser.navigate("http://localhost:5173/dual-view", wait_seconds=2.5)
        await browser.capture_screenshot("28_ssm_empty_workspace.png")

        # 29_ssm_frontal_uploaded
        await browser.navigate("http://localhost:5173/dual-view?view=frontal", wait_seconds=2.5)
        await browser.capture_screenshot("29_ssm_frontal_uploaded.png")

        # 30_ssm_lateral_uploaded
        await browser.navigate("http://localhost:5173/dual-view?view=lateral", wait_seconds=2.5)
        await browser.capture_screenshot("30_ssm_lateral_uploaded.png")

        # 31_ssm_both_uploaded
        await browser.navigate("http://localhost:5173/dual-view?sample=true", wait_seconds=2.5)
        await browser.capture_screenshot("31_ssm_both_uploaded.png")

        # 32_ssm_reconstruction_progress
        await browser.navigate("http://localhost:5173/dual-view?sample=true&reconstructing=true", wait_seconds=2.0)
        await browser.capture_screenshot("32_ssm_reconstruction_progress.png")

        # 33_ssm_successful_3d
        await browser.navigate("http://localhost:5173/dual-view?sample=true", wait_seconds=5.0)
        await browser.capture_screenshot("33_ssm_successful_3d.png")

        # 34_ssm_advanced_details
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const btn = btns.find(b => b.textContent.includes('Advanced Model Parameters') || b.textContent.includes('Hyperparameters'));
                if (btn) btn.click();
            })()
        """)
        await asyncio.sleep(1.0)
        await browser.capture_screenshot("34_ssm_advanced_details.png")

        # =============================================================
        # GROUP 5: SESSION HISTORY & DOCUMENTATION (Screenshots 35-40)
        # =============================================================
        print("\n--- GROUP 5: SESSION HISTORY & DOCUMENTATION ---")

        # Ensure history is populated
        await browser.evaluate(seed_history_js)

        # 35_session_history_list
        await browser.navigate("http://localhost:5173/history", wait_seconds=2.5)
        await browser.capture_screenshot("35_session_history_list.png")

        # 40_session_history_search
        await browser.evaluate("""
            (() => {
                const inp = document.querySelector('input[placeholder*="Search"]');
                if (inp) {
                    inp.value = 'Cardio';
                    inp.dispatchEvent(new Event('input', { bubbles: true }));
                }
            })()
        """)
        await asyncio.sleep(1.0)
        await browser.capture_screenshot("40_session_history_search.png")

        # 36_session_history_restore
        # Click Reopen on the first item
        await browser.evaluate("""
            (() => {
                const reopenBtns = Array.from(document.querySelectorAll('button')).filter(b => b.textContent.includes('Reopen'));
                if (reopenBtns.length > 0) reopenBtns[0].click();
            })()
        """)
        await asyncio.sleep(2.5)
        await browser.capture_screenshot("36_session_history_restore.png")

        # 37_docs_research_overview
        await browser.navigate("http://localhost:5173/docs", wait_seconds=2.5)
        await browser.capture_screenshot("37_docs_research_overview.png")

        # 38_docs_model_inventory
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const btn = btns.find(b => b.textContent.includes('Models') || b.textContent.includes('Registry'));
                if (btn) btn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("38_docs_model_inventory.png")

        # 39_docs_clinical_benchmarks
        await browser.evaluate("""
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const btn = btns.find(b => b.textContent.includes('Benchmarks') || b.textContent.includes('Performance'));
                if (btn) btn.click();
            })()
        """)
        await asyncio.sleep(1.5)
        await browser.capture_screenshot("39_docs_clinical_benchmarks.png")

        print("\nAll 40 screenshots captured successfully!")

    finally:
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
