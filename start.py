#!/usr/bin/env python3
"""
Launcher for the Tiny Object Detection system.

Modes:
  python start.py           — starts backend + frontend (development)
  python start.py --prod    — starts backend only (no reload)
  python start.py --backend — backend only
  python start.py --frontend — frontend only
"""
import os
import sys
import time
import socket
import subprocess
import urllib.request
import json
import argparse
import webbrowser
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def get_public_ip() -> str:
    """Gets the public IP for localtunnel password verification."""
    for url in ["https://loca.lt/mytunnelpassword", "https://api.ipify.org"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=3) as resp:
                return resp.read().decode().strip()
        except Exception:
            pass
    return None


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def print_banner():
    print("=" * 72)
    print("   TINY OBJECT DETECTION — ADVERSE WEATHER RESEARCH SYSTEM v4.0  ")
    print("=" * 72)


def check_model() -> bool:
    """Verify that at least one YOLO checkpoint is present."""
    print("\n[1/4] Checking model checkpoints...")
    validate_script = ROOT / "scripts" / "validate_model.py"
    if not validate_script.exists():
        print("[WARNING] scripts/validate_model.py not found — skipping model check.")
        return True
    result = subprocess.run(
        [sys.executable, str(validate_script)],
        check=False, capture_output=False,
    )
    return result.returncode == 0


def check_frontend_deps() -> bool:
    """Ensure npm packages are installed."""
    print("\n[2/4] Checking frontend dependencies...")
    frontend_dir = ROOT / "frontend"
    if not (frontend_dir / "node_modules").exists():
        print("[INFO] Installing npm packages...")
        npm = "npm.cmd" if os.name == "nt" else "npm"
        try:
            subprocess.run([npm, "install"], cwd=frontend_dir, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] npm install failed: {e}")
            return False
    print("[OK] Frontend dependencies ready.")
    return True


def wait_for_backend(url: str = "http://127.0.0.1:8000/api/health", timeout: int = 45) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode())
                    # Accept both 'healthy' and 'loading' (model still initializing)
                    if data.get("status") in ("healthy", "loading"):
                        return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def launch_backend(prod: bool = False) -> subprocess.Popen:
    """Launch the FastAPI backend."""
    print("\n[3/4] Launching FastAPI backend on http://localhost:8000...")
    backend_main = ROOT / "backend" / "main.py"
    if prod:
        cmd = [sys.executable, "-m", "uvicorn",
               "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
    else:
        cmd = [sys.executable, str(backend_main)]
    proc = subprocess.Popen(cmd, cwd=str(ROOT))
    print("[INFO] Waiting for backend to initialize (may take ~30s for model load)...")
    if wait_for_backend():
        print("[OK] Backend is live at http://localhost:8000")
    else:
        print("[WARNING] Backend slow to start — continuing anyway...")
    return proc


def launch_frontend() -> subprocess.Popen:
    """Launch the Vite React frontend in dev mode."""
    print("\n[4/4] Launching React frontend on http://localhost:2020...")
    frontend_dir = ROOT / "frontend"
    npm = "npm.cmd" if os.name == "nt" else "npm"
    return subprocess.Popen([npm, "run", "dev"], cwd=str(frontend_dir))


def launch_tunnel(frontend_dir: Path):
    """Start localtunnel HTTPS tunnel for mobile access."""
    tunnel_script = frontend_dir / "tunnel.js"
    if not tunnel_script.exists():
        return None, None

    url_holder = [None]
    proc = subprocess.Popen(
        ["node", str(tunnel_script)],
        cwd=str(frontend_dir),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )

    def _read():
        for line in iter(proc.stdout.readline, ""):
            if "Live Tunnel URL:" in line:
                url_holder[0] = line.split("Live Tunnel URL:")[-1].strip()
                break

    threading.Thread(target=_read, daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < 8 and url_holder[0] is None:
        time.sleep(0.3)

    return proc, url_holder[0]


def print_access_info(tunnel_url: str = None):
    lan_ip   = get_lan_ip()
    pub_ip   = get_public_ip()
    print("\n" + "=" * 72)
    print("             AI OBJECT DETECTION SYSTEM IS RUNNING!              ")
    print("=" * 72)
    print(f"  PC / Desktop  (HTTP):          http://localhost:2020")
    print(f"  Local network (HTTP):          http://{lan_ip}:2020")
    if tunnel_url:
        print(f"  Mobile phone  (HTTPS):         {tunnel_url}")
        if pub_ip:
            print(f"  Tunnel password (if prompted): {pub_ip}")
    else:
        print(f"  Mobile phone  (Wi-Fi HTTP):    http://{lan_ip}:2020")
    print("=" * 72)
    print("  API docs:  http://localhost:8000/docs")
    print("  Press Ctrl+C to stop all services.")
    print("=" * 72 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Launch the Object Detection system")
    parser.add_argument("--prod",     action="store_true", help="Production mode (no reload)")
    parser.add_argument("--backend",  action="store_true", help="Backend only")
    parser.add_argument("--frontend", action="store_true", help="Frontend only")
    args = parser.parse_args()

    print_banner()
    procs = []

    if args.frontend:
        check_frontend_deps()
        procs.append(launch_frontend())
    elif args.backend:
        check_model()
        procs.append(launch_backend(prod=args.prod))
    else:
        # Full stack
        check_model()
        check_frontend_deps()
        procs.append(launch_backend(prod=args.prod))
        fe_proc = launch_frontend()
        procs.append(fe_proc)

        print("\n[5/5] Starting HTTPS tunnel for mobile...")
        tunnel_proc, tunnel_url = launch_tunnel(ROOT / "frontend")
        if tunnel_proc:
            procs.append(tunnel_proc)
        print_access_info(tunnel_url)

        try:
            webbrowser.open("http://localhost:2020")
        except Exception:
            pass

    try:
        for p in procs:
            p.wait()
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down...")
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()
        print("[INFO] All services stopped.")


if __name__ == "__main__":
    main()
