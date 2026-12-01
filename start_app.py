from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
import webbrowser


PROJECT_ROOT = Path(__file__).resolve().parent
APP_URL = "http://127.0.0.1:8000"
PREDICT_URL = f"{APP_URL}/api/predict?fuel=petrol&horizon=1"


def wait_for_app(server: subprocess.Popen, timeout_seconds: int = 30) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        exit_code = server.poll()
        if exit_code is not None:
            raise RuntimeError(f"Forecast server exited during startup with code {exit_code}.")
        try:
            with urlopen(APP_URL, timeout=1) as page:
                if page.status != 200:
                    raise RuntimeError(f"Forecast page returned HTTP {page.status}.")
            with urlopen(PREDICT_URL, timeout=2) as response:
                payload = json.load(response)
                if not isinstance(payload, dict) or payload.get("model") != "B0_no_change":
                    raise RuntimeError("Forecast API returned an unexpected model response.")
            return
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Forecast API returned HTTP {exc.code}: {detail}") from exc
        except URLError:
            time.sleep(0.25)
    raise TimeoutError(f"Forecast server did not become ready at {APP_URL} within {timeout_seconds}s.")


def stop_server(server: subprocess.Popen) -> None:
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def main() -> None:
    subprocess.run([sys.executable, str(PROJECT_ROOT / "run.py")], cwd=PROJECT_ROOT, check=True)
    server = subprocess.Popen([sys.executable, str(PROJECT_ROOT / "app.py")], cwd=PROJECT_ROOT)
    try:
        wait_for_app(server)
        if not webbrowser.open_new_tab(APP_URL):
            raise RuntimeError(f"Could not open the forecast page in a browser: {APP_URL}")
        print(f"Forecast page opened at {APP_URL}. Press Ctrl+C to stop the server.")
        exit_code = server.wait()
        if exit_code != 0:
            raise subprocess.CalledProcessError(exit_code, server.args)
    except KeyboardInterrupt:
        print("\nStopping forecast server.")
    finally:
        stop_server(server)


if __name__ == "__main__":
    main()
