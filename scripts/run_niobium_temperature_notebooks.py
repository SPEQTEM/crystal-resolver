"""Execute the Nb–O region notebooks sequentially and preserve logs and figures."""

from __future__ import annotations

import argparse
import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "niobium_temperature_comparison"
NAMES = [
    "series1_thick",
    "series2_thick",
    "series3_thick",
    "series4_thick",
    "series5_thick",
    "series1_thin",
    "series2_thin",
    "series3_thin",
]
FIGURES = {
    7: "geometry_and_background",
    9: "profile_heatmap",
    13: "diagnostic_peak_tracks",
    15: "transition_and_return_path",
    17: "widths_and_confounders",
    19: "mixture_model_adequacy",
    21: "oxide_checks",
    23: "geometry_sensitivity",
}


def run(names: list[str] | None = None) -> None:
    os.chdir(ROOT)
    os.environ["JUPYTER_PATH"] = str(ROOT / ".venv/share/jupyter")
    OUT.mkdir(parents=True, exist_ok=True)
    status = []
    if names is not None and (OUT / "batch_status.json").exists():
        previous = json.loads((OUT / "batch_status.json").read_text())
        status = [record for record in previous if record["series"] not in names]
    for name in NAMES if names is None else names:
        filename = (
            "track_niobium_oxide_temperature_series.ipynb"
            if name == "series1_thick"
            else f"track_niobium_oxide_temperature_{name}.ipynb"
        )
        path = ROOT / "nbk_ignored" / filename
        notebook = nbformat.read(path, as_version=4)
        started = perf_counter()
        record = {
            "series": name,
            "notebook": str(path),
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        status.append(record)
        (OUT / "batch_status.json").write_text(json.dumps(status, indent=2))
        print(f"START {name}", flush=True)
        with (OUT / f"{name}.log").open("w") as log:

            class LoggingClient(NotebookClient):
                series_name = name
                output_log = log

                def process_message(self, msg, cell, cell_index):
                    if msg.get("msg_type") == "stream":
                        output = msg["content"].get("text", "")
                        self.output_log.write(output)
                        self.output_log.flush()
                        print(f"[{self.series_name}] {output}", end="", flush=True)
                    return super().process_message(msg, cell, cell_index)

            def cell_start(cell, cell_index, series_name=name, output_log=log, **kwargs):
                print(f"[{series_name}] cell {cell_index}", flush=True)
                output_log.write(f"Cell {cell_index}\n")
                output_log.flush()

            client = LoggingClient(
                notebook,
                timeout=900,
                kernel_name="crystal-resolver",
                resources={"metadata": {"path": str(ROOT)}},
                on_cell_start=cell_start,
            )
            try:
                client.execute()
                record["status"] = "complete"
            except Exception as exc:  # noqa: BLE001 - save failed output and continue the batch
                record["status"] = "failed"
                record["error"] = f"{type(exc).__name__}: {exc}"
                log.write(record["error"])
                print(f"FAILED {name}: {record['error']}", flush=True)
            finally:
                nbformat.write(notebook, path)
                record["execution_seconds"] = perf_counter() - started
                (OUT / "batch_status.json").write_text(json.dumps(status, indent=2))
        if record["status"] == "complete":
            results = ROOT / "results" / f"niobium_temperature_{name}"
            for cell_index, label in FIGURES.items():
                for output in notebook.cells[cell_index].get("outputs", []):
                    png = output.get("data", {}).get("image/png")
                    if png:
                        (results / f"{label}.png").write_bytes(base64.b64decode(png))
            print(f"COMPLETE {name}: {record['execution_seconds']:.1f} s", flush=True)
    failures = [r["series"] for r in status if r["status"] != "complete"]
    if failures:
        raise RuntimeError(f"Notebooks need repair and rerun: {failures}")
    print("ALL NOTEBOOKS COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        nargs="+",
        choices=NAMES,
        help="Rerun selected regions, retaining other regions' batch status",
    )
    run(parser.parse_args().series)
