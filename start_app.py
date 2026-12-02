"""Start the forecast page, running the pipeline first only if no completed run exists.

    python start_app.py            # reuse the latest completed run if present
    python start_app.py --rerun    # always run the full pipeline first (~10-15 min)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
import webbrowser

from app import CONFIG_PATH, latest_completed_run

PROJECT_ROOT = Path(__file__).resolve().parent
APP_URL = "http://127.0.0.1:8000"
PREDICT_URL = f"{APP_URL}/api/predict?fuel=petrol&horizon=1"


def wait_for_app(server: subprocess.Popen, timeout_seconds: int = 30) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Forecast server exited during startup with code {server.returncode}.")
        try:
            with urlopen(PREDICT_URL, timeout=2) as response:
                payload = json.load(response)
            if not {"demand", "price"}.issubset(payload):
                raise RuntimeError("Forecast API returned an unexpected response.")
            return
        except HTTPError as exc:
            raise RuntimeError(f"Forecast API returned HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')}") from exc
        except URLError:
            time.sleep(0.25)
    raise TimeoutError(f"Forecast server did not become ready at {APP_URL} within {timeout_seconds}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun", action="store_true", help="Run the full pipeline before serving")
    args = parser.parse_args()
    import yaml
    runs = PROJECT_ROOT / yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")).get("output_dir", "artifacts") / "runs"
    try:
        if args.rerun:
            raise FileNotFoundError
        latest_completed_run(runs)
    except FileNotFoundError:
        subprocess.run([sys.executable, str(PROJECT_ROOT / "run.py")], cwd=PROJECT_ROOT, check=True)
    server = subprocess.Popen([sys.executable, str(PROJECT_ROOT / "app.py")], cwd=PROJECT_ROOT)
    try:
        wait_for_app(server)
        webbrowser.open_new_tab(APP_URL)
        print(f"Forecast page opened at {APP_URL}. Press Ctrl+C to stop the server.")
        server.wait()
    except KeyboardInterrupt:
        print("\nStopping forecast server.")
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
