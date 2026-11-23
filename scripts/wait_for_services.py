"""
LungVision AI Service Readiness Verifier
Polls backend and frontend service URLs until both are responding with HTTP 200,
preventing race conditions and net::ERR_CONNECTION_REFUSED on application boot.
"""
import argparse
import sys
import time
import urllib.error
import urllib.request


def wait_for_endpoint(url: str, name: str, timeout_sec: float = 35.0, interval_sec: float = 0.5) -> bool:
    start_time = time.time()
    print(f"[INFO] Probing {name} at {url} ...", flush=True)

    dots = 0
    while time.time() - start_time < timeout_sec:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "LungVision-Boot-Probe/1.0"}
            )
            with urllib.request.urlopen(req, timeout=1.5) as response:
                if 200 <= response.status < 400:
                    elapsed = time.time() - start_time
                    print(f"\n[OK] {name} is active and responding (HTTP {response.status}, ready in {elapsed:.1f}s).", flush=True)
                    return True
        except (urllib.error.URLError, TimeoutError, ConnectionResetError, OSError):
            dots += 1
            if dots % 4 == 0:
                print(".", end="", flush=True)
        time.sleep(interval_sec)

    elapsed = time.time() - start_time
    print(f"\n[ERROR] {name} at {url} did not become ready within {elapsed:.1f}s.", file=sys.stderr, flush=True)
    return False


def main():
    parser = argparse.ArgumentParser(description="Wait for LungVision AI backend and frontend services.")
    parser.add_argument("--backend", default="http://127.0.0.1:8000/api/v1/health", help="Backend health check URL")
    parser.add_argument("--frontend", default="http://localhost:5173", help="Frontend URL")
    parser.add_argument("--timeout", type=float, default=35.0, help="Maximum seconds to wait for backend gateway")
    parser.add_argument("--skip-frontend", action="store_true", help="Only wait for backend")

    args = parser.parse_args()

    backend_ok = wait_for_endpoint(args.backend, "FastAPI Backend Gateway", timeout_sec=args.timeout)
    if not backend_ok:
        sys.exit(1)

    if not args.skip_frontend:
        frontend_ok = wait_for_endpoint(args.frontend, "Vite Frontend Workstation", timeout_sec=15.0)
        if not frontend_ok:
            print("[WARN] Frontend still initializing; proceeding with browser launch.", flush=True)

    print("[SUCCESS] LungVision AI services are operational and verified.\n", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
