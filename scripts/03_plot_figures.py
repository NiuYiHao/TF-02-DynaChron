import argparse
import sys

import matplotlib as mpl
import pandas as pd
from matplotlib.figure import Figure

from dynachron.trajectory_figure import trajectory_figure
from dynachron.utils import (
    get_project_root,
    load_config,
    seed_everything,
    staged_output,
)


def sample_figure(df: pd.DataFrame) -> Figure:
    fig = Figure(figsize=(6, 4), layout="constrained")
    ax = fig.subplots()
    positions = range(len(df))
    ax.bar(positions, df["value"], color="#287AA0")
    ax.set_xticks(positions, df["sample_id"])
    ax.set_xlabel("Sample")
    ax.set_ylabel("Value")
    if df.empty:
        ax.text(0.5, 0.5, "0 qualifying samples", transform=ax.transAxes, ha="center")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Plot figures.")
    parser.add_argument(
        "--config", default="configs/default.yaml", help="Path to config file"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["project"]["seed"])
    root = get_project_root()
    results = root / cfg["paths"]["results_dir"]
    metrics = pd.read_csv(results / "main_metrics.csv", dtype={"sample_id": "string"})
    out_path = root / cfg["paths"]["figures_dir"] / "Fig1.pdf"
    with (
        staged_output(out_path) as tmp,
        mpl.rc_context(
            {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}
        ),
    ):
        if cfg["project"]["mode"] == "np5":
            fig = trajectory_figure(metrics, results, cfg["figure"])
        else:
            fig = sample_figure(metrics)
        fig.savefig(tmp, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    sys.stdout.write(f"Figure saved to {out_path}\n")


if __name__ == "__main__":
    main()
