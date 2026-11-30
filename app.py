from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import yaml

from src.data import load_monthly_master
from src.price_stage import forecast_future_price


PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_runtime() -> tuple[pd.DataFrame, dict]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {CONFIG_PATH}")

    data_path = PROJECT_ROOT / str(config.get("data_path", "data/processed/monthly_master.csv"))
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Prepared data not found: {data_path}. Run `python prepare_data.py` first."
        )
    return load_monthly_master(data_path), config


def make_handler(data: pd.DataFrame, config: dict) -> type[SimpleHTTPRequestHandler]:
    class ForecastHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

        def do_GET(self) -> None:
            request = urlparse(self.path)
            if request.path != "/api/predict":
                super().do_GET()
                return

            params = parse_qs(request.query)
            fuel = params.get("fuel", ["petrol"])[0].strip().lower()
            if fuel != "petrol":
                self._send_json(422, {
                    "error": "Only Delhi petrol is currently supported; a diesel price model is not available."
                })
                return

            try:
                horizon = int(params.get("horizon", ["1"])[0])
            except ValueError:
                self._send_json(400, {"error": "horizon must be 1, 3, 6, or 12 months."})
                return

            try:
                result = forecast_future_price(
                    data,
                    horizon=horizon,
                    initial_train_rows=int(config.get("stage2_min_train_rows", 48)),
                    release_lags_months=config.get("release_lags_months", {}),
                    price_target_release_lag_months=int(
                        config.get("retail_price_target_release_lag_months", 0)
                    ),
                )
            except ValueError as exc:
                self._send_json(422, {"error": str(exc)})
                return
            self._send_json(200, result)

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
    parser = argparse.ArgumentParser(description="Serve the petrol price forecast page.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    data, config = load_runtime()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(data, config))
    print(f"Open http://{args.host}:{args.port} in your browser.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping forecast server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
