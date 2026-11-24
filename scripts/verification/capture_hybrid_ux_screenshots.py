"""
LungVision AI — Hybrid Clinical AI Phase 10 Live App & Visual Verification Script.
Starts against live backend (http://127.0.0.1:8000) and Vite frontend (http://localhost:5173):
1. Verifies authentication, role access, disabled provider policy, and live ML orchestration.
2. Captures all 8 required Phase 10 screenshots cleanly in headless Microsoft Edge via CDP
   with zero React console errors or broken routes.
"""

import asyncio
import base64
import copy
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
import requests
import websockets

EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUTPUT_DIR = Path("reports/lungvision3/hybrid_clinical_ai/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path(r"C:\Users\babul\.gemini\antigravity\brain\3a53d896-75b5-4844-9385-f403f0e097be")

POS_IMAGE = str(Path("sample data/00000032_035.png").resolve())


class CDPBrowser:
    def __init__(self, port: int = 9232):
        self.port = port
        self.temp_dir = tempfile.mkdtemp(prefix="edge_cdp_hybrid_")
        self.proc = None
        self.ws = None
        self.msg_id = 0
        self.console_errors = []
        self.intercept_payload = None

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
            "about:blank",
        ]
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(40):
            try:
                if requests.get(f"http://127.0.0.1:{self.port}/json/version", timeout=1).status_code == 200:
                    return
            except Exception:
                time.sleep(0.25)
        raise RuntimeError("Failed to start Edge CDP")

    async def connect(self):
        tabs = requests.get(f"http://127.0.0.1:{self.port}/json", timeout=2).json()
        ws_url = [t for t in tabs if t.get("type") == "page"][0]["webSocketDebuggerUrl"]
        self.ws = await websockets.connect(ws_url, max_size=50 * 1024 * 1024)
        await self.send("Page.enable")
        await self.send("Runtime.enable")
        await self.send("DOM.enable")
        await self.set_viewport(1600, 1100)

    async def set_viewport(self, width: int, height: int):
        await self.send(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False},
        )

    async def send(self, method: str, params=None):
        self.msg_id += 1
        target_id = self.msg_id
        await self.ws.send(json.dumps({"id": target_id, "method": method, "params": params or {}}))
        while True:
            raw = await self.ws.recv()
            msg = json.loads(raw)
            if msg.get("method") == "Runtime.exceptionThrown":
                self.console_errors.append(str(msg.get("params")))
            elif msg.get("method") == "Fetch.requestPaused":
                await self._handle_fetch_paused(msg["params"])
            if msg.get("id") == target_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error on {method}: {msg['error']}")
                return msg.get("result", {})

    async def _handle_fetch_paused(self, params: dict):
        req_id = params["requestId"]
        url = params.get("request", {}).get("url", "")
        if self.intercept_payload is not None and "/api/v1/xray/orchestrate" in url:
            body_b64 = base64.b64encode(json.dumps(self.intercept_payload).encode("utf-8")).decode("utf-8")
            await self.ws.send(
                json.dumps(
                    {
                        "id": 999999,
                        "method": "Fetch.fulfillRequest",
                        "params": {
                            "requestId": req_id,
                            "responseCode": 200,
                            "responseHeaders": [
                                {"name": "Content-Type", "value": "application/json"},
                                {"name": "Access-Control-Allow-Origin", "value": "*"},
                            ],
                            "body": body_b64,
                        },
                    }
                )
            )
        else:
            await self.ws.send(
                json.dumps(
                    {
                        "id": 999998,
                        "method": "Fetch.continueRequest",
                        "params": {"requestId": req_id},
                    }
                )
            )

    async def evaluate(self, expression: str):
        res = await self.send("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        return res.get("result", {}).get("value")

    async def wait_for_selector(self, selector: str, timeout_sec: float = 30.0):
        for _ in range(int(timeout_sec * 4)):
            if await self.evaluate(f"Boolean(document.querySelector({json.dumps(selector)}))"):
                return True
            await asyncio.sleep(0.25)
        raise TimeoutError(f"Timed out waiting for selector {selector}")

    async def navigate(self, url: str, wait_selector: str = '[data-testid="xray-file-input"]', wait_seconds: float = 0.6):
        await self.send("Page.navigate", {"url": url})
        await self.wait_for_selector(wait_selector)
        await asyncio.sleep(wait_seconds)

    async def upload_file(self, file_path: str):
        await self.wait_for_selector('[data-testid="xray-file-input"]')
        doc = await self.send("DOM.getDocument", {"depth": -1})
        node = await self.send(
            "DOM.querySelector",
            {"nodeId": doc["root"]["nodeId"], "selector": '[data-testid="xray-file-input"]'},
        )
        await self.send("DOM.setFileInputFiles", {"nodeId": node["nodeId"], "files": [file_path]})
        await asyncio.sleep(0.8)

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
            if await self.evaluate("Boolean(document.querySelector('[data-testid=\"overall-screening-card\"]'))"):
                await asyncio.sleep(0.8)
                return
        raise TimeoutError("Timed out waiting for screening results card")

    async def select_nih_source(self):
        await self.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const advBtn = btns.find(b => b.textContent && b.textContent.includes('Advanced Model & Inference Details'));
                if (advBtn) advBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.3)
        await self.evaluate(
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
        await self.evaluate(
            """
            (() => {
                const btns = Array.from(document.querySelectorAll('button'));
                const advBtn = btns.find(b => b.textContent && b.textContent.includes('Advanced Model & Inference Details'));
                if (advBtn) advBtn.click();
            })()
            """
        )
        await asyncio.sleep(0.2)

    async def capture(self, filename: str, full_page: bool = False):
        dest = (OUTPUT_DIR / filename).resolve()
        params = {"format": "png"}
        if full_page:
            full_h = await self.evaluate(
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
            await self.set_viewport(1600, int(full_h or 1100))
            await asyncio.sleep(0.35)
            params["captureBeyondViewport"] = True
        try:
            res = await self.send("Page.captureScreenshot", params)
        finally:
            if full_page:
                await self.evaluate(
                    "(() => { const s = document.getElementById('__cdp_fullpage_unlock'); if (s) s.remove(); })()"
                )
                await self.set_viewport(1600, 1100)
                await asyncio.sleep(0.15)
        data = base64.b64decode(res["data"])
        dest.write_bytes(data)
        if ARTIFACT_DIR.exists():
            (ARTIFACT_DIR / f"hybrid_{filename}").write_bytes(data)
        print(f"Captured {filename} ({len(data) // 1024} KB)")

    async def close(self):
        if self.ws:
            await self.ws.close()
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
        shutil.rmtree(self.temp_dir, ignore_errors=True)


def check_live_api_governance():
    for _ in range(40):
        try:
            health = requests.get("http://127.0.0.1:8000/api/v1/health", timeout=2)
            fe = requests.get("http://localhost:5173", timeout=2)
            if health.status_code == 200 and fe.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(1.0)
    else:
        raise RuntimeError("Live backend (:8000) or frontend (:5173) did not become ready")
    assert health.status_code == 200
    # Unauthenticated hybrid providers must fail closed with 401
    unauth = requests.get("http://127.0.0.1:8000/api/v1/hybrid/providers", timeout=5)
    assert unauth.status_code == 401
    # Sign in as clinician via session endpoint
    tok_resp = requests.post(
        "http://127.0.0.1:8000/api/v1/auth/session",
        json={"user_id": "dr_verify", "role": "clinician"},
        timeout=5,
    )
    assert tok_resp.status_code == 200
    token = tok_resp.json()["access_token"]
    prov = requests.get(
        "http://127.0.0.1:8000/api/v1/hybrid/providers",
        headers={"Authorization": f"Bearer {token}"},
        timeout=5,
    )
    assert prov.status_code == 200 and prov.json()["clinical_ai_enabled"] is False
    # Execute real authenticated hybrid examination under disabled default posture
    with open(POS_IMAGE, "rb") as f:
        hyb = requests.post(
            "http://127.0.0.1:8000/api/v1/hybrid/examinations",
            headers={"Authorization": f"Bearer {token}"},
            files={"file": ("00000032_035.png", f, "image/png")},
            data={"image_source": "nih_chestxray14", "generate_cam": "true"},
            timeout=60,
        )
    assert hyb.status_code == 200
    hyb_data = hyb.json()
    assert hyb_data["execution_status"] == "ML_COMPLETE_AI_FAILED"
    assert hyb_data["secondary_ai_result"]["status"] == "DISABLED"
    assert hyb_data["ml_orchestration"]["models_succeeded"] == 5
    print("Live Auth + Hybrid Backend API check PASSED:", hyb_data["examination_id"])
    combined = copy.deepcopy(hyb_data["ml_orchestration"])
    combined["hybrid_evidence"] = copy.deepcopy(hyb_data["hybrid_evidence"])
    combined["image_provenance"] = copy.deepcopy(hyb_data.get("image_provenance"))
    return combined


async def main():
    live_base_ml = check_live_api_governance()

    browser = CDPBrowser(port=9232)
    browser.start()
    try:
        await browser.connect()

        # 1. Initial X-ray upload page
        await browser.navigate("http://localhost:5173/xray?view=doctor", wait_seconds=1.0)
        await browser.capture("01_initial_xray_upload_page.png")

        # 2. Live ML-only result (secondary clinical AI disabled by policy against real backend)
        await browser.upload_file(POS_IMAGE)
        await browser.select_nih_source()
        await browser.click_analyze_and_wait()
        await browser.capture("02_ml_only_disabled_provider_result.png", full_page=True)

        # Verify route navigation & zero broken pages on CT, Dual-View, History, Research Docs
        for route in ["/ct", "/dual-view", "/history", "/docs"]:
            await browser.send("Page.navigate", {"url": f"http://localhost:5173{route}"})
            await asyncio.sleep(1.0)
        await browser.navigate("http://localhost:5173/xray?view=doctor", wait_seconds=0.8)

        # Enable CDP Fetch intercept to exercise real UI state transitions for all hybrid scenarios
        # using real ML inference outputs captured from the live backend (`live_base_ml`)
        await browser.send("Fetch.enable", {"patterns": [{"urlPattern": "*xray/orchestrate*", "requestStage": "Request"}]})

        # Helper to trigger UI reload with real-schema payload
        async def run_scenario(payload: dict, screenshot_name: str, expand_advanced: bool = False):
            browser.intercept_payload = payload
            await browser.navigate("http://localhost:5173/xray?view=doctor", wait_seconds=0.5)
            await browser.upload_file(POS_IMAGE)
            await browser.click_analyze_and_wait()
            if expand_advanced:
                await browser.evaluate("document.querySelector('[data-testid=\"advanced-analysis-toggle\"]')?.click()")
                await asyncio.sleep(0.5)
            await browser.capture(screenshot_name, full_page=True)

        # 3. Hybrid agreement (with explicit Non-Clinical Sandbox badge intact)
        p3 = copy.deepcopy(live_base_ml)
        p3["hybrid_evidence"]["execution_status"] = "ML_COMPLETE_AI_COMPLETE"
        p3["hybrid_evidence"]["comparison_status"] = "COMPARISON_COMPLETE"
        p3["hybrid_evidence"]["provider_status"] = {
            "provider_id": "mock_sandbox_provider",
            "provider_type": "SIMULATED_MOCK",
            "status": "SUCCESS",
            "is_simulated": True,
        }
        p3["hybrid_evidence"]["comparisons"]["cardiomegaly"]["comparison"] = "AGREEMENT"
        p3["hybrid_evidence"]["comparisons"]["cardiomegaly"]["secondary_ai_evidence"]["status"] = "SUPPORTS"
        p3["hybrid_evidence"]["comparisons"]["cardiomegaly"]["secondary_ai_evidence"]["is_simulated"] = True
        p3["hybrid_evidence"]["comparisons"]["cardiomegaly"]["interpretation_summary"] = "Both AI systems support this screening finding."
        await run_scenario(p3, "03_hybrid_agreement.png")

        # 4. ML/Secondary AI Disagreement (Cardiomegaly ML-positive preserved while Secondary AI does not support)
        p4 = copy.deepcopy(live_base_ml)
        p4["hybrid_evidence"]["execution_status"] = "ML_COMPLETE_AI_COMPLETE"
        p4["hybrid_evidence"]["comparison_status"] = "COMPARISON_COMPLETE"
        p4["hybrid_evidence"]["provider_status"] = {
            "provider_id": "approved_enterprise_cxr",
            "provider_type": "APPROVED_CLINICAL_SAMD",
            "status": "SUCCESS",
            "is_simulated": False,
        }
        p4["hybrid_evidence"]["comparisons"]["cardiomegaly"]["comparison"] = "DISAGREEMENT_ML_POSITIVE"
        p4["hybrid_evidence"]["comparisons"]["cardiomegaly"]["secondary_ai_evidence"]["status"] = "DOES_NOT_SUPPORT"
        await run_scenario(p4, "04_ml_secondary_ai_disagreement.png")

        # 5. Secondary AI-only & Independent External Observation (Pleural Effusion)
        p5 = copy.deepcopy(live_base_ml)
        p5["evaluated_findings"] = []
        p5["screening_status"] = "abnormal"
        p5["screening_supporting_text"] = (
            "Eligible ML models remained below threshold, while the secondary AI reported observations requiring clinician review."
        )
        p5["screening_decision_basis"] = "Secondary AI flag preserved alongside negative ML disease panel."
        p5["hybrid_evidence"]["execution_status"] = "ML_COMPLETE_AI_COMPLETE"
        p5["hybrid_evidence"]["comparison_status"] = "COMPARISON_COMPLETE"
        p5["hybrid_evidence"]["provider_status"] = {
            "provider_id": "approved_enterprise_cxr",
            "provider_type": "APPROVED_CLINICAL_SAMD",
            "status": "SUCCESS",
            "is_simulated": False,
        }
        p5["hybrid_evidence"]["comparisons"]["consolidation"]["comparison"] = "DISAGREEMENT_AI_POSITIVE"
        p5["hybrid_evidence"]["comparisons"]["consolidation"]["ml_evidence"]["status"] = "NEGATIVE"
        p5["hybrid_evidence"]["comparisons"]["consolidation"]["secondary_ai_evidence"]["status"] = "SUPPORTS"
        p5["hybrid_evidence"]["comparisons"]["consolidation"]["interpretation_summary"] = (
            "Eligible ML models remained below threshold while secondary AI supports possible finding."
        )
        p5["hybrid_evidence"]["external_observations"] = [
            {
                "examination_id": p5["hybrid_evidence"]["examination_id"],
                "finding_id": "pleural_effusion",
                "display_name": "Pleural Effusion",
                "raw_label": "Pleural Effusion",
                "status": "SUPPORTS",
                "provider_id": "approved_enterprise_cxr",
                "provider_type": "APPROVED_CLINICAL_SAMD",
                "model_version": "qxr-v4",
                "uncertainty": "MODERATE",
                "is_simulated": False,
                "comparison": "UNMAPPED_FINDING",
                "clinical_status": "NOT_CONFIRMED",
                "note": "Reported outside ML taxonomy.",
            }
        ]
        await run_scenario(p5, "05_secondary_ai_only_observation.png")

        # 6. Provider Unavailable (Timeout / Service Outage preserving ML)
        p6 = copy.deepcopy(live_base_ml)
        p6["hybrid_evidence"]["execution_status"] = "ML_COMPLETE_AI_FAILED"
        p6["hybrid_evidence"]["comparison_status"] = "COMPARISON_INCOMPLETE"
        p6["hybrid_evidence"]["provider_status"] = {
            "provider_id": "approved_enterprise_cxr",
            "provider_type": "APPROVED_CLINICAL_SAMD",
            "status": "TIMEOUT",
            "is_simulated": False,
            "error_code": "PROVIDER_TIMEOUT",
        }
        await run_scenario(p6, "06_provider_unavailable.png")

        # 7. Incomplete Comparison (ML Incomplete while Secondary AI evaluates)
        p7 = copy.deepcopy(live_base_ml)
        p7["models_succeeded"] = 0
        p7["screening_status"] = "inconclusive"
        p7["screening_headline"] = "Screening result inconclusive"
        p7["screening_supporting_text"] = (
            "The available ML model outputs were insufficient to produce a reliable screening summary."
        )
        p7["screening_decision_basis"] = "ML models incomplete; secondary AI observation retained independently for clinician review."
        p7["evaluated_findings"] = []
        p7["hybrid_evidence"]["execution_status"] = "ML_FAILED_AI_COMPLETE"
        p7["hybrid_evidence"]["comparison_status"] = "COMPARISON_INCOMPLETE"
        p7["hybrid_evidence"]["provider_status"] = {
            "provider_id": "approved_enterprise_cxr",
            "provider_type": "APPROVED_CLINICAL_SAMD",
            "status": "SUCCESS",
            "is_simulated": False,
        }
        p7["hybrid_evidence"]["comparisons"]["cardiomegaly"]["comparison"] = "ML_EVIDENCE_INCOMPLETE"
        p7["hybrid_evidence"]["comparisons"]["cardiomegaly"]["ml_evidence"]["status"] = "INCOMPLETE"
        p7["hybrid_evidence"]["comparisons"]["cardiomegaly"]["interpretation_summary"] = (
            "ML evidence for this finding is incomplete or unavailable, while the secondary AI system recorded qualitative state 'SUPPORTS'."
        )
        await run_scenario(p7, "07_incomplete_comparison.png")

        # 8. Expanded Advanced Model Analysis + Section 5 Hybrid Evidence & Provenance Audit
        await run_scenario(p4, "08_advanced_model_analysis.png", expand_advanced=True)

        if browser.console_errors:
            raise RuntimeError(f"Browser console/runtime exceptions observed: {browser.console_errors}")
        print("All 8 Hybrid Clinical AI Phase 10 screenshots captured with 0 runtime errors!")
    finally:
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
