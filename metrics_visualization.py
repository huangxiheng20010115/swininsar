"""Generate a metrics table and line plots for experiment summaries."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("KMP_AFFINITY", "disabled")

import matplotlib

matplotlib.use("Agg")  # Headless backend for environments without a display.
import matplotlib.pyplot as plt

DATA: Dict[str, Dict[str, float]] = {
    "A1": {
        "Loss": 0.0785,
        "PSNR": 23.44,
        "SSIM": 0.8619,
        "RMSE": 0.1256,
        "PhaseDerivVar": 0.2490,
        "Pseudocoherence": 0.9699,
        "ResidueCount": 0.0019,
    },
    "A2": {
        "Loss": 0.1608,
        "PSNR": 22.95,
        "SSIM": 0.8462,
        "RMSE": 0.1550,
        "PhaseDerivVar": 0.2223,
        "Pseudocoherence": 0.9728,
        "ResidueCount": 0.0010,
    },
    "A3": {
        "Loss": 0.0865,
        "PSNR": 23.16,
        "SSIM": 0.8525,
        "RMSE": 0.1356,
        "PhaseDerivVar": 0.2444,
        "Pseudocoherence": 0.9704,
        "ResidueCount": 0.0017,
    },
    "A4": {
        "Loss": 0.1785,
        "PSNR": 22.28,
        "SSIM": 0.8258,
        "RMSE": 0.1656,
        "PhaseDerivVar": 0.2265,
        "Pseudocoherence": 0.9726,
        "ResidueCount": 0.0011,
    },
    "A5": {
        "Loss": 0.1666,
        "PSNR": 22.96,
        "SSIM": 0.8464,
        "RMSE": 0.1544,
        "PhaseDerivVar": 0.2241,
        "Pseudocoherence": 0.9725,
        "ResidueCount": 0.0011,
    },
}

OUTPUT_DIR = Path("reports")
TABLE_PATH = OUTPUT_DIR / "metrics_table.md"
PLOT_PATH = OUTPUT_DIR / "metrics_line_plot.png"
EXCLUDED_METRICS = {"Loss"}


def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _to_dataframe() -> "Optional[\"pd.DataFrame\"]":
    try:
        import pandas as pd
    except ImportError:
        return None

    ordered_items: List[Dict[str, float]] = []
    for key in sorted(DATA.keys()):
        row = {"Model": key}
        row.update(DATA[key])
        ordered_items.append(row)

    df = pd.DataFrame(ordered_items)
    df.set_index("Model", inplace=True)
    to_drop = [metric for metric in EXCLUDED_METRICS if metric in df.columns]
    if to_drop:
        df.drop(columns=to_drop, inplace=True)
    return df


def _format_markdown_table(headers: Iterable[str], rows: Iterable[Iterable[float]]) -> str:
    headers = list(headers)
    header_line = " | ".join(headers)
    separator_line = " | ".join(["---"] * len(headers))
    row_lines = [" | ".join(f"{value:.4f}" if isinstance(value, float) else str(value) for value in row) for row in rows]
    return "\n".join([header_line, separator_line, *row_lines])


def save_table(df: Optional["pd.DataFrame"]) -> None:
    if df is None:
        raw_metrics = list(next(iter(DATA.values())).keys())
        metrics = [metric for metric in raw_metrics if metric not in EXCLUDED_METRICS]
        headers = ["Model", *metrics]
        rows = []
        for model in sorted(DATA.keys()):
            values = DATA[model]
            rows.append([model, *[values[m] for m in metrics]])
    else:
        headers = ["Model", *df.columns]
        rows = [[index, *df.loc[index].values.tolist()] for index in df.index]

    markdown_table = _format_markdown_table(headers, rows)
    TABLE_PATH.write_text(markdown_table)


def make_plots(df: Optional["pd.DataFrame"]) -> None:
    if df is None:
        models = sorted(DATA.keys())
        raw_metrics = list(next(iter(DATA.values())).keys())
        metrics = [metric for metric in raw_metrics if metric not in EXCLUDED_METRICS]
        values = {metric: [DATA[m][metric] for m in models] for metric in metrics}
    else:
        models = df.index.tolist()
        metrics = df.columns.tolist()
        values = {metric: df[metric].tolist() for metric in metrics}

    positive_metrics = ["PSNR", "SSIM", "Pseudocoherence"]
    lower_is_better_metrics = ["RMSE", "PhaseDerivVar", "ResidueCount"]

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

    for metric in positive_metrics:
        if metric in values:
            ax_top.plot(models, values[metric], marker="o", label=metric)
    ax_top.set_ylabel("Higher is better")
    ax_top.set_title("Test Metrics - Higher is better")
    ax_top.grid(True, alpha=0.3)
    ax_top.legend()

    for metric in lower_is_better_metrics:
        if metric in values:
            ax_bottom.plot(models, values[metric], marker="o", label=metric)
    ax_bottom.set_ylabel("Lower is better")
    ax_bottom.set_title("Test Metrics - Lower is better")
    ax_bottom.grid(True, alpha=0.3)
    ax_bottom.legend()

    plt.xlabel("Experiment")
    plt.tight_layout()
    fig.savefig(PLOT_PATH, dpi=300)
    plt.close(fig)


def main() -> None:
    _ensure_output_dir()
    df = _to_dataframe()
    save_table(df)
    make_plots(df)
    if df is not None:
        print(f"Markdown table saved to {TABLE_PATH}")
        print(f"Line chart saved to {PLOT_PATH}")
        print()
        try:
            print(df.to_markdown())
        except ImportError:
            print(df)
            print("Install 'tabulate' for prettier Markdown output.")
    else:
        print(f"Markdown table saved to {TABLE_PATH}")
        print(f"Line chart saved to {PLOT_PATH}")


if __name__ == "__main__":
    main()
