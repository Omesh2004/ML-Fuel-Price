"""Serve the forecast page and an API backed by the latest completed pipeline run.

GET /api/predict?fuel=petrol&horizon=1|3|6|12 returns the Stage-1 demand and
Stage-2 Delhi price forecasts (with 80% empirical intervals) that run.py
produced with the development-selected models.
"""
from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def latest_completed_run(runs_dir: Path) -> Path:
    for run in sorted((p for p in runs_dir.glob("*") if p.is_dir()), reverse=True):
        manifest = run / "run_manifest.json"
        if manifest.is_file() and (run / "future_forecasts.csv").is_file():
            if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "COMPLETED":
                return run
    raise FileNotFoundError(f"No completed run with future forecasts in {runs_dir}. Run `python run.py` first.")


def load_forecasts() -> tuple[pd.DataFrame, str]:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    run = latest_completed_run(PROJECT_ROOT / config.get("output_dir", "artifacts") / "runs")
    return pd.read_csv(run / "future_forecasts.csv"), run.name


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def forecast_payload(forecasts: pd.DataFrame, run_id: str, horizon: int) -> dict:
    rows = forecasts[forecasts["horizon"] == horizon]
    if rows.empty:
        raise ValueError(f"horizon must be one of {sorted(forecasts['horizon'].unique().tolist())} months.")
    out = {"run_id": run_id, "horizon_months": horizon, "fuel": "petrol"}
    for _, row in rows.iterrows():
        out[row["stage"]] = {k: _clean(row[k].item() if hasattr(row[k], "item") else row[k]) for k in
                             ("origin_month", "target_month", "model", "unit", "forecast", "lower_80",
                              "upper_80", "latest_observed_value")}
    out["price"]["location"] = "Delhi"
    out["demand"]["location"] = "All-India"
    return out


def make_handler(forecasts: pd.DataFrame, run_id: str) -> type[SimpleHTTPRequestHandler]:
    class ForecastHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

        def do_GET(self) -> None:
            request = urlparse(self.path)
            if request.path != "/api/predict":
                super().do_GET()
                return
            params = parse_qs(request.query)
            if params.get("fuel", ["petrol"])[0].strip().lower() != "petrol":
                self._send_json(422, {"error": "Only petrol is modelled in this project."})
                return
            try:
                horizon = int(params.get("horizon", ["1"])[0])
                self._send_json(200, forecast_payload(forecasts, run_id, horizon))
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return ForecastHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the petrol demand and price forecast page.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    forecasts, run_id = load_forecasts()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(forecasts, run_id))
    print(f"Serving forecasts from run {run_id}. Open http://{args.host}:{args.port} in your browser.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping forecast server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
